#!/usr/bin/env python3
"""
ontario_pole_crawler.py

Discover utility pole / streetlight / topographic point datasets across
Ontario municipal and county open data portals, and pull the Electric_LDC_V2
service territory backbone.

Subcommands
-----------
  discover   Crawl ArcGIS Hub, ArcGIS Online, and known CKAN portals for
             candidate datasets; classify, filter to Ontario, write inventory.
  probe      Hit each candidate feature layer's REST endpoint to confirm
             geometry type, field names, and record count.
  ldc        Download Electric_LDC_V2 service territory polygons to GeoJSON.
  munis      Download a municipal boundary layer (user-supplied URL from
             Ontario GeoHub) for spatial attribution.

Typical run
-----------
  python ontario_pole_crawler.py discover -o inventory.csv
  python ontario_pole_crawler.py probe -i inventory.csv -o inventory_probed.csv
  python ontario_pole_crawler.py ldc -o ldc_territories.geojson

Notes
-----
* Licensing matters: the inventory records the licence string each portal
  reports. Verify before commercial ingestion. ArcGIS Hub items frequently
  omit licence metadata; treat blank licence as "unknown", not "open".
* Politeness: default 4 workers, 0.25 s pacing per request, retries with
  backoff. These are public endpoints; don't hammer them.

Dependencies: requests (only). Python 3.9+.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from typing import Any, Iterator, Optional

import requests

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

ONTARIO_BBOX = (-95.16, 41.66, -74.32, 56.93)  # (xmin, ymin, xmax, ymax), EPSG:4326

ELECTRIC_LDC_LAYER = (
    "https://services3.arcgis.com/rk8xZnU4y64O5b4F/ArcGIS/rest/services/"
    "Electric_LDC_V2/FeatureServer/4"
)

ARCGIS_ONLINE_SEARCH = "https://www.arcgis.com/sharing/rest/search"
HUB_V3_DATASETS = "https://hub.arcgis.com/api/v3/datasets"

# Search phrases, from most to least specific. Bare "pole" is intentionally
# excluded from the *search* phase (too noisy at portal scale) but the
# classifier below still scores titles containing it.
SEARCH_PHRASES = [
    "utility pole",
    "utility poles",
    "hydro pole",
    "hydro poles",
    "streetlight",
    "street light",
    "street lights",
    "luminaire",
    "pole line",
    "topographic mapping pole",
]

# Known CKAN-based Ontario portals. Most Ontario municipalities are on ArcGIS
# Hub, which the Hub/AGO searches cover globally; CKAN needs per-portal calls.
CKAN_PORTALS = {
    "Toronto": "https://ckan0.cf.opendata.inter.prod-toronto.ca",
    "Ontario (provincial)": "https://data.ontario.ca",
}

POSITIVE_PATTERNS = [
    (re.compile(r"\butility\s+poles?\b", re.I), 5),
    (re.compile(r"\bhydro\s+poles?\b", re.I), 5),
    (re.compile(r"\bjoint[-\s]?use\b", re.I), 4),
    (re.compile(r"\bpole\s+line\b", re.I), 4),
    (re.compile(r"\bstreet\s?lights?\b", re.I), 3),
    (re.compile(r"\bluminaires?\b", re.I), 3),
    (re.compile(r"\bpoles?\b", re.I), 2),
    (re.compile(r"\btopographic\b", re.I), 1),
]
NEGATIVE_PATTERNS = [
    re.compile(r"\bflag\s?pole", re.I),
    re.compile(r"\bpole\s?vault", re.I),
    re.compile(r"\bpolling\b|\bpoll\b", re.I),
    re.compile(r"\bnorth\s+pole\b|\bsouth\s+pole\b", re.I),
    re.compile(r"\bfishing\b", re.I),
]

# --------------------------------------------------------------------------
# HTTP plumbing
# --------------------------------------------------------------------------

SESSION = requests.Session()
SESSION.headers.update(
    {"User-Agent": "ontario-pole-crawler/0.1 (open data discovery; contact: you@example.com)"}
)
PACE_SECONDS = 0.25


def get_json(url: str, params: Optional[dict] = None, retries: int = 4,
             timeout: int = 60) -> Optional[dict]:
    """GET with retry/backoff; returns parsed JSON or None."""
    backoff = 1.0
    for attempt in range(retries):
        try:
            time.sleep(PACE_SECONDS)
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, json.JSONDecodeError) as exc:
            if attempt == retries - 1:
                print(f"  ! giving up on {url}: {exc}", file=sys.stderr)
                return None
            time.sleep(backoff)
            backoff *= 2
    return None


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class Candidate:
    source: str              # arcgis_hub | arcgis_online | ckan:<portal>
    title: str
    owner: str = ""
    item_id: str = ""
    dataset_url: str = ""    # human-facing page
    service_url: str = ""    # REST feature layer / service url, if known
    description: str = ""
    licence: str = ""
    tags: str = ""
    extent: str = ""         # "xmin,ymin,xmax,ymax" if known
    score: int = 0
    in_ontario: Optional[bool] = None
    # filled by `probe`:
    geometry_type: str = ""
    record_count: str = ""
    fields: str = ""
    probe_status: str = ""

    def key(self) -> str:
        return self.item_id or (self.title.lower() + "|" + self.owner.lower())


def classify(title: str, description: str, tags: str) -> int:
    text = " ".join([title or "", description or "", tags or ""])
    if any(p.search(title or "") for p in NEGATIVE_PATTERNS):
        return 0
    score = 0
    for pattern, weight in POSITIVE_PATTERNS:
        if pattern.search(text):
            score += weight
    return score


def bbox_intersects_ontario(extent: Optional[list]) -> Optional[bool]:
    """extent as [[xmin, ymin], [xmax, ymax]] or [xmin, ymin, xmax, ymax]."""
    if not extent:
        return None
    try:
        if isinstance(extent[0], (list, tuple)):
            xmin, ymin = extent[0][0], extent[0][1]
            xmax, ymax = extent[1][0], extent[1][1]
        else:
            xmin, ymin, xmax, ymax = extent[:4]
    except (TypeError, IndexError, ValueError):
        return None
    oxmin, oymin, oxmax, oymax = ONTARIO_BBOX
    return not (xmax < oxmin or xmin > oxmax or ymax < oymin or ymin > oymax)


# --------------------------------------------------------------------------
# Source: ArcGIS Online item search
# --------------------------------------------------------------------------

def search_arcgis_online(phrase: str) -> Iterator[Candidate]:
    q = f'title:"{phrase}" AND (type:"Feature Service" OR type:"Map Service")'
    start = 1
    while start > 0:
        data = get_json(ARCGIS_ONLINE_SEARCH,
                        params={"f": "json", "q": q, "num": 100, "start": start})
        if not data or "results" not in data:
            return
        for item in data["results"]:
            yield Candidate(
                source="arcgis_online",
                title=item.get("title", ""),
                owner=item.get("owner", ""),
                item_id=item.get("id", ""),
                dataset_url=f"https://www.arcgis.com/home/item.html?id={item.get('id','')}",
                service_url=item.get("url") or "",
                description=(item.get("snippet") or "")[:500],
                licence=(item.get("licenseInfo") or "")[:200],
                tags=",".join(item.get("tags") or []),
                extent=json.dumps(item.get("extent") or []),
                in_ontario=bbox_intersects_ontario(item.get("extent")),
            )
        start = data.get("nextStart", -1)
        if start <= 0 or start > 10000:
            return


# --------------------------------------------------------------------------
# Source: ArcGIS Hub v3 dataset search
# --------------------------------------------------------------------------

def search_arcgis_hub(phrase: str) -> Iterator[Candidate]:
    page = 1
    while True:
        data = get_json(HUB_V3_DATASETS,
                        params={"q": phrase, "page[size]": 100, "page[number]": page})
        if not data or not data.get("data"):
            return
        for ds in data["data"]:
            attrs = ds.get("attributes", {}) or {}
            extent = attrs.get("extent")
            coords = extent.get("coordinates") if isinstance(extent, dict) else extent
            yield Candidate(
                source="arcgis_hub",
                title=attrs.get("name", ""),
                owner=attrs.get("source") or attrs.get("orgName") or "",
                item_id=ds.get("id", ""),
                dataset_url=f"https://hub.arcgis.com/datasets/{ds.get('id','')}",
                service_url=attrs.get("url") or "",
                description=(attrs.get("searchDescription") or attrs.get("description") or "")[:500],
                licence=(attrs.get("licenseInfo") or attrs.get("license") or "")[:200],
                tags=",".join(attrs.get("tags") or []),
                extent=json.dumps(coords or []),
                in_ontario=bbox_intersects_ontario(coords),
            )
        meta = data.get("meta", {}) or {}
        total_pages = (meta.get("stats", {}) or {}).get("totalPages") or meta.get("totalPages")
        if total_pages is not None and page >= int(total_pages):
            return
        if len(data["data"]) < 100:
            return
        page += 1
        if page > 50:  # hard stop
            return


# --------------------------------------------------------------------------
# Source: CKAN portals
# --------------------------------------------------------------------------

def search_ckan(portal_name: str, base_url: str, phrase: str) -> Iterator[Candidate]:
    data = get_json(f"{base_url.rstrip('/')}/api/3/action/package_search",
                    params={"q": f'"{phrase}"', "rows": 100})
    if not data or not data.get("success"):
        return
    for pkg in data["result"].get("results", []):
        res_urls = [r.get("url", "") for r in pkg.get("resources", [])]
        service = next((u for u in res_urls if "/FeatureServer" in u or "/MapServer" in u), "")
        yield Candidate(
            source=f"ckan:{portal_name}",
            title=pkg.get("title", ""),
            owner=(pkg.get("organization") or {}).get("title", "") if pkg.get("organization") else "",
            item_id=pkg.get("id", ""),
            dataset_url=f"{base_url.rstrip('/')}/dataset/{pkg.get('name','')}",
            service_url=service,
            description=(pkg.get("notes") or "")[:500],
            licence=pkg.get("license_title") or pkg.get("license_id") or "",
            tags=",".join(t.get("name", "") for t in pkg.get("tags", [])),
            in_ontario=True,  # portal is Ontario-scoped by construction
        )


# --------------------------------------------------------------------------
# discover
# --------------------------------------------------------------------------

def cmd_discover(args: argparse.Namespace) -> None:
    candidates: dict[str, Candidate] = {}

    def ingest(it: Iterator[Candidate], label: str) -> None:
        n = 0
        for c in it:
            c.score = classify(c.title, c.description, c.tags)
            if c.score < args.min_score:
                continue
            if c.in_ontario is False:
                continue
            prev = candidates.get(c.key())
            if prev is None or c.score > prev.score:
                candidates[c.key()] = c
            n += 1
        print(f"  {label}: {n} kept")

    for phrase in SEARCH_PHRASES:
        print(f"[discover] phrase: {phrase!r}")
        ingest(search_arcgis_hub(phrase), "arcgis_hub")
        ingest(search_arcgis_online(phrase), "arcgis_online")
        for portal_name, base in CKAN_PORTALS.items():
            ingest(search_ckan(portal_name, base, phrase), f"ckan:{portal_name}")

    rows = sorted(candidates.values(), key=lambda c: -c.score)
    write_csv(args.output, rows)
    print(f"[discover] wrote {len(rows)} candidates -> {args.output}")


# --------------------------------------------------------------------------
# probe
# --------------------------------------------------------------------------

def probe_one(c: Candidate) -> Candidate:
    url = (c.service_url or "").rstrip("/")
    if not url:
        c.probe_status = "no service url"
        return c
    # Normalize: if service root (…/FeatureServer), enumerate layer 0..n and
    # take the first point layer; if already a layer url, probe directly.
    layer_urls: list[str] = []
    if re.search(r"/(Feature|Map)Server/\d+$", url):
        layer_urls = [url]
    elif re.search(r"/(Feature|Map)Server$", url):
        root = get_json(url, params={"f": "json"})
        if root:
            for lyr in (root.get("layers") or []):
                layer_urls.append(f"{url}/{lyr.get('id')}")
        if not layer_urls:
            c.probe_status = "service root unreadable or empty"
            return c
    else:
        c.probe_status = "not an ArcGIS REST url"
        return c

    for lu in layer_urls[:8]:
        meta = get_json(lu, params={"f": "json"})
        if not meta:
            continue
        gtype = meta.get("geometryType", "")
        cnt = get_json(f"{lu}/query",
                       params={"where": "1=1", "returnCountOnly": "true", "f": "json"})
        count = str((cnt or {}).get("count", ""))
        if gtype == "esriGeometryPoint" or lu == layer_urls[-1]:
            c.service_url = lu
            c.geometry_type = gtype
            c.record_count = count
            c.fields = ",".join(f.get("name", "") for f in (meta.get("fields") or [])[:25])
            c.probe_status = "ok"
            if gtype == "esriGeometryPoint":
                break
    if not c.probe_status:
        c.probe_status = "no readable layers"
    return c


def cmd_probe(args: argparse.Namespace) -> None:
    rows = read_csv(args.input)
    print(f"[probe] probing {len(rows)} candidates with {args.workers} workers")
    out: list[Candidate] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(probe_one, c): c for c in rows}
        for i, fut in enumerate(as_completed(futures), 1):
            out.append(fut.result())
            if i % 25 == 0:
                print(f"  …{i}/{len(rows)}")
    out.sort(key=lambda c: (c.geometry_type != "esriGeometryPoint", -c.score))
    write_csv(args.output, out)
    n_pts = sum(1 for c in out if c.geometry_type == "esriGeometryPoint")
    print(f"[probe] wrote {len(out)} rows ({n_pts} point layers) -> {args.output}")


# --------------------------------------------------------------------------
# ldc / munis: paged GeoJSON download of an ArcGIS feature layer
# --------------------------------------------------------------------------

def download_layer_geojson(layer_url: str, out_path: str, where: str = "1=1") -> int:
    layer_url = layer_url.rstrip("/")
    features: list[dict] = []
    offset = 0
    page = 2000
    while True:
        data = get_json(f"{layer_url}/query", params={
            "where": where, "outFields": "*", "f": "geojson",
            "resultOffset": offset, "resultRecordCount": page,
        })
        if not data:
            break
        batch = data.get("features", [])
        features.extend(batch)
        print(f"  fetched {len(batch)} (total {len(features)})")
        if len(batch) < page:
            break
        offset += page
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": features}, fh)
    return len(features)


def cmd_ldc(args: argparse.Namespace) -> None:
    n = download_layer_geojson(ELECTRIC_LDC_LAYER, args.output)
    print(f"[ldc] wrote {n} LDC territory features -> {args.output}")
    print("[ldc] next: join OEB Yearbook metrics on LDC name "
          "(watch for name variants, e.g. 'Hydro One Networks Inc.')")


def cmd_munis(args: argparse.Namespace) -> None:
    n = download_layer_geojson(args.layer_url, args.output)
    print(f"[munis] wrote {n} municipal boundary features -> {args.output}")


# --------------------------------------------------------------------------
# CSV I/O
# --------------------------------------------------------------------------

FIELDNAMES = [f for f in Candidate.__dataclass_fields__]  # preserves order


def write_csv(path: str, rows: list[Candidate]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        w.writeheader()
        for c in rows:
            w.writerow(asdict(c))


def read_csv(path: str) -> list[Candidate]:
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            row = {k: v for k, v in row.items() if k in FIELDNAMES}
            if row.get("score"):
                row["score"] = int(float(row["score"]))
            if row.get("in_ontario") in ("True", "true"):
                row["in_ontario"] = True
            elif row.get("in_ontario") in ("False", "false"):
                row["in_ontario"] = False
            else:
                row["in_ontario"] = None
            out.append(Candidate(**row))
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("discover", help="crawl portals for candidate datasets")
    d.add_argument("-o", "--output", default="inventory.csv")
    d.add_argument("--min-score", type=int, default=3,
                   help="classifier threshold (default 3; lower = noisier)")
    d.set_defaults(func=cmd_discover)

    p = sub.add_parser("probe", help="verify candidate feature layers")
    p.add_argument("-i", "--input", default="inventory.csv")
    p.add_argument("-o", "--output", default="inventory_probed.csv")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_probe)

    l = sub.add_parser("ldc", help="download Electric_LDC_V2 territories")
    l.add_argument("-o", "--output", default="ldc_territories.geojson")
    l.set_defaults(func=cmd_ldc)

    m = sub.add_parser("munis", help="download a municipal boundary layer")
    m.add_argument("layer_url", help="ArcGIS REST layer URL from Ontario GeoHub")
    m.add_argument("-o", "--output", default="municipal_boundaries.geojson")
    m.set_defaults(func=cmd_munis)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
