#!/usr/bin/env python3
"""
download_points.py

Bulk-download point features (poles / streetlights / luminaires) from the
layers confirmed by `ontario_pole_crawler.py probe`.

Ontario membership is decided per *layer*, not per point: each layer's
extent is fetched from its REST API (returnExtentOnly, outSR=4326) and
tested against the Electric_LDC_V2 service-territory polygons. Layers whose
extent centroid or corners fall inside an LDC territory are downloaded in
full; everything else is skipped and noted in the manifest.

Outputs
-------
  data/points/<slug>.geojson.gz   one gzipped GeoJSON per accepted layer
  data/points/manifest.csv        one row per candidate layer with outcome

Usage
-----
  python download_points.py [-i data/inventory_probed.csv]
                            [--ldc data/ldc_territories.geojson]
                            [-o data/points] [--workers 6]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from ontario_pole_crawler import get_json

# --------------------------------------------------------------------------
# Ontario mask from LDC territory polygons (pure-python ray casting)
# --------------------------------------------------------------------------

def load_rings(ldc_path: str) -> list[list[tuple[float, float]]]:
    """Outer rings of every (Multi)Polygon in the LDC GeoJSON."""
    with open(ldc_path, encoding="utf-8") as fh:
        fc = json.load(fh)
    rings: list[list[tuple[float, float]]] = []
    for feat in fc.get("features", []):
        geom = feat.get("geometry") or {}
        gtype, coords = geom.get("type"), geom.get("coordinates") or []
        polys = coords if gtype == "MultiPolygon" else [coords] if gtype == "Polygon" else []
        for poly in polys:
            if poly:
                rings.append([(x, y) for x, y in poly[0]])
    return rings


def ring_bbox(ring: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return min(xs), min(ys), max(xs), max(ys)


class OntarioMask:
    def __init__(self, ldc_path: str):
        self.rings = load_rings(ldc_path)
        self.bboxes = [ring_bbox(r) for r in self.rings]

    def contains(self, x: float, y: float) -> bool:
        for (bx0, by0, bx1, by1), ring in zip(self.bboxes, self.rings):
            if not (bx0 <= x <= bx1 and by0 <= y <= by1):
                continue
            inside = False
            j = len(ring) - 1
            for i in range(len(ring)):
                xi, yi = ring[i]
                xj, yj = ring[j]
                if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                    inside = not inside
                j = i
            if inside:
                return True
        return False


# --------------------------------------------------------------------------
# Per-layer work
# --------------------------------------------------------------------------

def layer_extent_4326(url: str) -> tuple[float, float, float, float] | None:
    data = get_json(f"{url}/query", params={
        "where": "1=1", "returnExtentOnly": "true", "f": "json", "outSR": "4326",
    })
    ext = (data or {}).get("extent") or {}
    try:
        xmin, ymin, xmax, ymax = ext["xmin"], ext["ymin"], ext["xmax"], ext["ymax"]
    except (KeyError, TypeError):
        return None
    if not all(isinstance(v, (int, float)) for v in (xmin, ymin, xmax, ymax)):
        return None
    return xmin, ymin, xmax, ymax


def extent_in_ontario(ext: tuple[float, float, float, float], mask: OntarioMask) -> bool:
    xmin, ymin, xmax, ymax = ext
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    probes = [(cx, cy), (xmin, ymin), (xmin, ymax), (xmax, ymin), (xmax, ymax)]
    return any(mask.contains(x, y) for x, y in probes)


def slugify(row: dict) -> str:
    base = f'{row["owner"]}_{row["title"]}'.lower()
    base = re.sub(r"[^a-z0-9]+", "-", base).strip("-")[:80]
    h = hashlib.sha1(row["service_url"].encode()).hexdigest()[:8]
    return f"{base}-{h}"


def download_layer(url: str, out_path: str) -> tuple[int, str]:
    """Paged full download to gzipped GeoJSON. Returns (n_features, status)."""
    meta = get_json(url, params={"f": "json"}) or {}
    page = min(2000, int(meta.get("maxRecordCount") or 1000))
    if page <= 0:
        page = 1000
    features: list[dict] = []
    offset = 0
    while True:
        data = get_json(f"{url}/query", params={
            "where": "1=1", "outFields": "*", "f": "geojson", "outSR": "4326",
            "resultOffset": offset, "resultRecordCount": page,
        })
        if data is None:
            return len(features), "query failed mid-download" if features else "query failed"
        batch = data.get("features") or []
        features.extend(batch)
        if len(batch) < page:
            break
        offset += page
        if offset > 2_000_000:
            return len(features), "aborted: >2M features"
    if not features:
        return 0, "empty"
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": features}, fh)
    return len(features), "ok"


def process(row: dict, mask: OntarioMask, out_dir: str) -> dict:
    url = row["service_url"].rstrip("/")
    result = {
        "title": row["title"], "owner": row["owner"], "service_url": url,
        "score": row["score"], "record_count": row["record_count"],
        "file": "", "n_downloaded": 0, "status": "",
    }
    ext = layer_extent_4326(url)
    if ext is None:
        result["status"] = "no extent from api"
        return result
    result["extent_4326"] = ",".join(f"{v:.4f}" for v in ext)
    if not extent_in_ontario(ext, mask):
        result["status"] = "outside ontario"
        return result
    slug = slugify(row)
    out_path = os.path.join(out_dir, f"{slug}.geojson.gz")
    n, status = download_layer(url, out_path)
    result["n_downloaded"] = n
    result["status"] = status
    result["file"] = f"{slug}.geojson.gz" if status in ("ok", "aborted: >2M features") and n else ""
    return result


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

MANIFEST_FIELDS = ["title", "owner", "service_url", "score", "record_count",
                   "extent_4326", "file", "n_downloaded", "status"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-i", "--input", default="data/inventory_probed.csv")
    ap.add_argument("--ldc", default="data/ldc_territories.geojson")
    ap.add_argument("-o", "--out-dir", default="data/points")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mask = OntarioMask(args.ldc)
    print(f"[mask] {len(mask.rings)} LDC polygons loaded")

    rows = list(csv.DictReader(open(args.input, encoding="utf-8")))
    cand: dict[str, dict] = {}
    for r in rows:
        if (r["probe_status"] == "ok" and r["geometry_type"] == "esriGeometryPoint"
                and r["in_ontario"] != "False" and r["service_url"]
                and r["service_url"] not in cand):
            cand[r["service_url"]] = r
    print(f"[select] {len(cand)} unique candidate point layers")

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process, r, mask, args.out_dir) for r in cand.values()]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            results.append(res)
            if res["status"] == "ok":
                print(f'  [{i}/{len(cand)}] ok {res["n_downloaded"]:>7} {res["title"][:45]!r} ({res["owner"][:25]})')
            if i % 50 == 0:
                print(f"  …{i}/{len(cand)} processed")

    results.sort(key=lambda r: -r["n_downloaded"])
    manifest = os.path.join(args.out_dir, "manifest.csv")
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(results)

    n_ok = sum(1 for r in results if r["file"])
    n_feat = sum(r["n_downloaded"] for r in results)
    n_out = sum(1 for r in results if r["status"] == "outside ontario")
    print(f"[done] {n_ok} layers downloaded ({n_feat:,} features), "
          f"{n_out} outside Ontario, manifest -> {manifest}")


if __name__ == "__main__":
    main()
