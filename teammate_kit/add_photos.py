"""
Add new photos to the dataset folder.

For every image in --new (JPG/JPEG/PNG, and HEIC if pillow-heif is installed):
  1. read latitude/longitude from the photo's EXIF GPS (photos without GPS are skipped and listed)
  2. rotate it upright (apply the EXIF orientation), shrink so the long side is 1024 px, save as JPG
  3. append a row (file_name, Latitude, Longitude) to <dataset>/metadata.csv

Usage:
    python add_photos.py --new new_photos --dataset my_data
    python add_photos.py --new new_photos --dataset my_data --dry-run     # only report, change nothing
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageOps

try:  # optional HEIC support:  pip install pillow-heif
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC = True
except ImportError:
    HEIC = False

EXTS = {".jpg", ".jpeg", ".png"} | ({".heic", ".heif"} if HEIC else set())


def _deg(v, ref):
    d, m, s = (float(x) for x in v)
    val = d + m / 60 + s / 3600
    return -val if ref in ("S", "W") else val


def read_gps(img: Image.Image):
    gps = img.getexif().get_ifd(0x8825)  # GPSInfo
    if not gps or 2 not in gps or 4 not in gps:
        return None
    lat, lon = _deg(gps[2], gps.get(1, "N")), _deg(gps[4], gps.get(3, "E"))
    if lat == 0 and lon == 0:
        return None
    return lat, lon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True, help="Folder with the new photos")
    ap.add_argument("--dataset", default="my_data", help="Dataset folder containing metadata.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    ds = Path(a.dataset)
    meta = ds / "metadata.csv"
    with open(meta, newline="") as f:
        rows = list(csv.DictReader(f))
    existing = {r["file_name"] for r in rows}
    gps_of = {r["file_name"]: (float(r["Latitude"]), float(r["Longitude"])) for r in rows}
    print(f"dataset now: {len(rows)} photos")

    files = sorted(p for p in Path(a.new).rglob("*") if p.suffix.lower() in EXTS)
    skipped_heic = sorted(p for p in Path(a.new).rglob("*") if p.suffix.lower() in {".heic", ".heif"} and not HEIC)
    added, no_gps, already = [], [], []
    for p in files:
        img = Image.open(p)
        g = read_gps(img)
        if g is None:
            no_gps.append(p.name)
            continue
        name = p.stem + ".jpg"
        old = gps_of.get(name)
        if old and abs(old[0] - g[0]) < 2e-5 and abs(old[1] - g[1]) < 2e-5:
            already.append(p.name)  # same file name and same spot: already in the dataset
            continue
        k = 1
        while name in existing:  # avoid clashing with an existing file name
            name = f"{p.stem}_{k}.jpg"
            k += 1
        existing.add(name)
        if not a.dry_run:
            out = ImageOps.exif_transpose(img).convert("RGB")
            out.thumbnail((1024, 1024))
            out.save(ds / name, "JPEG", quality=90)
        added.append({"file_name": name, "Latitude": g[0], "Longitude": g[1]})

    if added and not a.dry_run:
        with open(meta, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file_name", "Latitude", "Longitude"])
            w.writerows(added)
    print(f"{'would add' if a.dry_run else 'added'}: {len(added)} photos -> dataset total {len(rows) + len(added)}")
    if already:
        print(f"skipped, already in dataset ({len(already)}): {', '.join(already[:20])}{' ...' if len(already) > 20 else ''}")
    if no_gps:
        print(f"SKIPPED, no GPS in EXIF ({len(no_gps)}): {', '.join(no_gps[:20])}{' ...' if len(no_gps) > 20 else ''}")
    if skipped_heic:
        print(f"SKIPPED HEIC ({len(skipped_heic)}): run  pip install pillow-heif  and rerun")


if __name__ == "__main__":
    main()
