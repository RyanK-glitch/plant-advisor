"""Stage 2: builds the field fine-tuning dataset for the plant disease classifier.

The field photos come to about 6 GB, so they live outside the project, in ../plant-field-training
unless FIELD_DATA_DIR says otherwise. Everything this script writes goes into that folder. The
project itself is only READ from (its lab images in data/processed, for the top-up and the
duplicate check).

The field folder needs the downloaded datasets listed in SOURCES below: raw/plantdoc,
raw/shabrina_potato, raw/iari_wheat, raw/ethiopia_wheat, and train_images (Paddy Doctor).

Run the stages in order from the project folder. Each one picks up where it left off and stops
itself after --budget seconds, so just keep running it until it prints "DONE":
    python scripts/data_prep/build_field_dataset.py inventory
    python scripts/data_prep/build_field_dataset.py hash        # perceptual hashes (repeat until DONE)
    python scripts/data_prep/build_field_dataset.py plan        # duplicates, splits, oversampling
    python scripts/data_prep/build_field_dataset.py copy        # writes dataset/ and test_field/ (repeat until DONE)
    python scripts/data_prep/build_field_dataset.py report

Output
    dataset/train/<14 classes>   field images (+ oversampled copies) + lab top-up
    dataset/val/<14 classes>     field images + lab top-up (no oversampling)
    test_field/<classes>         held-out field images, never trained on (PlantDoc test + 15% per source)
    merge_report/                inventory, duplicate lists, split plan, counts, README
"""
import argparse
import csv
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("FIELD_DATA_DIR", PROJECT.parent / "plant-field-training")).expanduser().resolve()
RAW = ROOT / "raw"
REPORT = ROOT / "merge_report"
CLASSES = [
    "maize_common_rust", "maize_gray_leaf_spot", "maize_healthy", "maize_northern_leaf_blight",
    "potato_early_blight", "potato_healthy", "potato_late_blight",
    "rice_brown_spot", "rice_healthy", "rice_leaf_blast", "rice_neck_blast",
    "wheat_brown_rust", "wheat_healthy", "wheat_yellow_rust",
]
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# For each source: (folder relative to ROOT, the class it belongs to, a fixed split or None)
SOURCES = {
    "plantdoc": [
        ("raw/plantdoc/train/Corn rust leaf", "maize_common_rust", "trainval"),
        ("raw/plantdoc/train/Corn Gray leaf spot", "maize_gray_leaf_spot", "trainval"),
        ("raw/plantdoc/train/Corn leaf blight", "maize_northern_leaf_blight", "trainval"),
        ("raw/plantdoc/train/Potato leaf early blight", "potato_early_blight", "trainval"),
        ("raw/plantdoc/train/Potato leaf late blight", "potato_late_blight", "trainval"),
        ("raw/plantdoc/test/Corn rust leaf", "maize_common_rust", "test"),
        ("raw/plantdoc/test/Corn Gray leaf spot", "maize_gray_leaf_spot", "test"),
        ("raw/plantdoc/test/Corn leaf blight", "maize_northern_leaf_blight", "test"),
        ("raw/plantdoc/test/Potato leaf early blight", "potato_early_blight", "test"),
        ("raw/plantdoc/test/Potato leaf late blight", "potato_late_blight", "test"),
    ],
    "shabrina_potato": [
        ("raw/shabrina_potato/Phytopthora", "potato_late_blight", None),
        ("raw/shabrina_potato/Healthy", "potato_healthy", None),
    ],
    "iari_wheat": [
        (f"raw/iari_wheat/WheatLeafRust/{s}/{c}", cls, s)
        for s in ("train", "val", "test") for c, cls in (("diseased", "wheat_brown_rust"), ("control", "wheat_healthy"))
    ],
    "ethiopia_wheat": [
        ("raw/ethiopia_wheat/stripe_rust", "wheat_yellow_rust", None),
        ("raw/ethiopia_wheat/Healthy", "wheat_healthy", None),
    ],
    "paddy_doctor": [
        ("train_images/blast", "rice_leaf_blast", None),
        ("train_images/brown_spot", "rice_brown_spot", None),
        ("train_images/normal", "rice_healthy", None),
    ],
}

DUP_DELETE = 4      # pHash bits apart: basically the same photo, keep just one
DUP_GROUP = 8       # pHash bits apart: look-alikes, keep them all but in the same split
LAB_LEAK = 6        # pHash bits apart: a field photo that matches a lab image gets dropped
VAL_FRAC, TEST_FRAC = 0.15, 0.15
LAB_TOPUP = 100     # lab images added to train per class (300 if a class has no field photos at all)
LAB_TOPUP_NO_FIELD = 300
LAB_VAL = 20        # lab images added to val per class
MIN_TRAIN = 300     # top a class's field train photos up to this many by copying (4 copies of any one at most)
MAX_SIDE = 1024


def popcount64(x):
    return np.bitwise_count(x.view(np.uint64)).astype(np.int16)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def open_image(path, size_hint=1024):
    im = Image.open(path)
    try:
        im.draft("RGB", (size_hint, size_hint))  # decodes huge JPEGs at a lower resolution, much faster
    except Exception:
        pass
    return ImageOps.exif_transpose(im).convert("RGB")


# ---------------------------------------------------------------- stages

def inventory(args):
    rows = []
    for source, folders in SOURCES.items():
        for folder, cls, split in folders:
            d = ROOT / folder
            if not d.is_dir():
                print(f"  missing: {folder}")
                continue
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in IMG:
                    rows.append({"source": source, "path": str(p.relative_to(ROOT)), "class": cls,
                                 "given_split": split or "", "orig_folder": folder})
    write_csv(REPORT / "inventory.csv", rows, ["source", "path", "class", "given_split", "orig_folder"])
    print(Counter((r["source"], r["class"]) for r in rows))
    print(f"{len(rows)} field images. DONE")


def hash_stage(args):
    start = time.time()
    todo = [("field", r["path"], ROOT / r["path"]) for r in read_csv(REPORT / "inventory.csv")]
    lab_cache = Path.home() / "phash_reference.csv"  # hashes of the project's 11,881 lab images, reused if they're already there
    out = REPORT / "phash.csv"
    done = {(r["kind"], r["path"]) for r in read_csv(out)} if out.exists() else set()
    if not any(k == "lab" for k, _ in done):
        lab_rows = read_csv(lab_cache) if lab_cache.exists() else []
        if lab_rows:
            with open(out, "a", newline="") as f:
                w = csv.writer(f)
                if not done:
                    w.writerow(["kind", "path", "phash"])
                for r in lab_rows:
                    w.writerow(["lab", r["path"], r["phash"]])
                    done.add(("lab", r["path"]))
        else:
            todo += [("lab", str(p.relative_to(PROJECT)), p) for split in ("train", "val", "test")
                     for p in sorted((PROJECT / "data/processed" / split).rglob("*")) if p.suffix.lower() in IMG]
    import imagehash
    new = not out.exists()
    n = 0
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["kind", "path", "phash"])
        for kind, rel, full in todo:
            if (kind, rel) in done:
                continue
            if time.time() - start > args.budget:
                print(f"hashed {n} this run; run again to continue")
                return
            try:
                w.writerow([kind, rel, str(imagehash.phash(open_image(full, 512)))])
            except Exception as error:
                print(f"  unreadable {rel}: {error}")
                w.writerow([kind, rel, ""])
            n += 1
    print(f"hashed {n} this run. DONE")


def plan(args):
    rng = random.Random(42)
    inv = read_csv(REPORT / "inventory.csv")
    hashes = {(r["kind"], r["path"]): r["phash"] for r in read_csv(REPORT / "phash.csv")}
    unreadable = [r for r in inv if not hashes.get(("field", r["path"]))]
    inv = [r for r in inv if hashes.get(("field", r["path"]))]
    h = np.array([int(hashes[("field", r["path"])], 16) for r in inv], dtype=np.uint64)
    lab = np.array([int(v, 16) for (k, _), v in hashes.items() if k == "lab" and v], dtype=np.uint64)
    print(f"{len(inv)} field images, {len(lab)} lab images hashed")

    # 1. Field photos that match a lab image. These could leak into the old test set.
    lab_min = np.array([popcount64(lab ^ x).min() for x in h]) if len(lab) else np.full(len(h), 64)
    leak = lab_min <= LAB_LEAK

    # 2. Group field photos that look alike (union-find)
    parent = list(range(len(h)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    near = []
    for i in range(len(h)):
        d = popcount64(h[i + 1:] ^ h[i])
        for j in np.flatnonzero(d <= DUP_GROUP) + i + 1:
            parent[find(i)] = find(int(j))
            if d[j - i - 1] <= DUP_DELETE:
                near.append((i, int(j), int(d[j - i - 1])))

    # 3. Near-identical photos: keep the first, drop the rest, and note any that disagree on the label
    drop, conflicts = set(), []
    for i, j, dist in near:
        if i in drop or j in drop or leak[i] or leak[j]:
            continue
        if inv[i]["class"] != inv[j]["class"]:
            conflicts.append((inv[i]["path"], inv[i]["class"], inv[j]["path"], inv[j]["class"], dist))
            drop.update((i, j))  # same picture with two different labels, so we trust neither
        else:
            drop.add(j)

    # 4. Splits. Use the source's own split where it has one; otherwise split by look-alike group,
    #    separately for each source and class
    split = {}
    groups = defaultdict(list)
    for i, r in enumerate(inv):
        if leak[i] or i in drop:
            continue
        g = r["given_split"]
        if g in ("train", "val", "test"):
            split[i] = g
        else:
            groups[(r["source"], r["class"], g)].append(i)
    for (source, cls, given), members in groups.items():
        by_group = defaultdict(list)
        for i in members:
            by_group[find(i)].append(i)
        keys = list(by_group)
        rng.shuffle(keys)
        total = len(members)
        n_test = 0 if given == "trainval" else round(TEST_FRAC * total)
        n_val = round(VAL_FRAC * total)
        filled = Counter()
        for k in keys:
            target = "test" if filled["test"] < n_test else "val" if filled["val"] < n_val else "train"
            for i in by_group[k]:
                split[i] = target
            filled[target] += len(by_group[k])

    rows = []
    for i, r in enumerate(inv):
        status = "lab_duplicate" if leak[i] else "near_duplicate" if i in drop else split.get(i, "?")
        rows.append({**r, "phash": hashes[("field", r["path"])], "min_hamming_to_lab": int(lab_min[i]),
                     "split": status})
    for r in unreadable:
        rows.append({**r, "phash": "", "min_hamming_to_lab": "", "split": "unreadable"})
    fields = ["source", "path", "class", "given_split", "orig_folder", "phash", "min_hamming_to_lab", "split"]
    write_csv(REPORT / "plan_field.csv", rows, fields)
    write_csv(REPORT / "label_conflicts.csv",
              [dict(zip(["path_a", "class_a", "path_b", "class_b", "hamming"], c)) for c in conflicts],
              ["path_a", "class_a", "path_b", "class_b", "hamming"])

    # 5. Top up with lab images from the main project (we only read from it)
    field_train = Counter(r["class"] for r in rows if r["split"] == "train")
    lab_rows = []
    for cls in CLASSES:
        for lab_split, n in (("train", LAB_TOPUP_NO_FIELD if field_train[cls] == 0 else LAB_TOPUP), ("val", LAB_VAL)):
            folder = PROJECT / "data/processed" / lab_split / cls
            pool = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG)
            for p in random.Random(f"{cls}-{lab_split}").sample(pool, min(n, len(pool))):
                lab_rows.append({"source": "lab_topup", "path": str(p), "class": cls, "split": lab_split})
    write_csv(REPORT / "plan_lab.csv", lab_rows, ["source", "path", "class", "split"])

    # 6. How many times to copy each class's field train photos
    factors = {cls: (min(4, -(-MIN_TRAIN // field_train[cls])) if 0 < field_train[cls] < MIN_TRAIN else 1)
               for cls in CLASSES}
    (REPORT / "oversampling.json").write_text(json.dumps(
        {"min_field_train_per_class": MIN_TRAIN, "max_copies": 4, "factors": factors}, indent=2))

    status = Counter(r["split"] for r in rows)
    print("field image status:", dict(status))
    print("label conflicts (same picture, different labels):", len(conflicts))
    print("oversampling factors:", {k: v for k, v in factors.items() if v > 1})
    print("DONE")


def copy_stage(args):
    start = time.time()
    jobs = []
    factors = json.loads((REPORT / "oversampling.json").read_text())["factors"]
    for r in read_csv(REPORT / "plan_field.csv"):
        if r["split"] not in ("train", "val", "test"):
            continue
        base = r["source"] + "__" + Path(r["path"]).stem
        dest_root = ROOT / ("test_field" if r["split"] == "test" else f"dataset/{r['split']}")
        copies = factors[r["class"]] if r["split"] == "train" else 1
        for k in range(copies):
            name = base + (f"__dup{k}" if k else "") + ".jpg"
            jobs.append((ROOT / r["path"], dest_root / r["class"] / name, k == 0))
    for r in read_csv(REPORT / "plan_lab.csv"):
        src = Path(r["path"])
        jobs.append((src, ROOT / "dataset" / r["split"] / r["class"] / ("lab__" + src.stem + ".jpg"), True))
    for cls in CLASSES:  # all 14 class folders in train and val, even empty ones, or train_field.py's class check fails
        for s in ("train", "val"):
            (ROOT / "dataset" / s / cls).mkdir(parents=True, exist_ok=True)

    n = 0
    for src, dest, primary in jobs:
        if dest.exists():
            continue
        if time.time() - start > args.budget:
            print(f"copied {n} this run; run again to continue")
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        first = dest.with_name(dest.name.split("__dup")[0] + ".jpg") if not primary else None
        if first is not None and first.exists():
            dest.write_bytes(first.read_bytes())  # extra copy for oversampling; the first one is already resized
        else:
            im = open_image(src, MAX_SIDE)
            im.thumbnail((MAX_SIDE, MAX_SIDE))
            im.save(dest, quality=92)
        n += 1
    print(f"copied {n} this run. DONE")


def report(args):
    counts = defaultdict(Counter)
    for split_dir, label in ((ROOT / "dataset/train", "train"), (ROOT / "dataset/val", "val"), (ROOT / "test_field", "test_field")):
        for cls in CLASSES:
            d = split_dir / cls
            files = list(d.glob("*.jpg")) if d.is_dir() else []
            counts[cls][f"{label}_total"] = len(files)
            counts[cls][f"{label}_lab"] = sum(f.name.startswith("lab__") for f in files)
            counts[cls][f"{label}_dup_copies"] = sum("__dup" in f.name for f in files)
    rows = [{"class": c, **counts[c]} for c in CLASSES]
    fields = ["class"] + sorted({k for c in CLASSES for k in counts[c]})
    write_csv(REPORT / "final_counts.csv", rows, fields)
    plan = read_csv(REPORT / "plan_field.csv")
    by_source = Counter((r["source"], r["split"]) for r in plan)
    write_csv(REPORT / "field_by_source.csv",
              [{"source": s, "status": st, "images": n} for (s, st), n in sorted(by_source.items())],
              ["source", "status", "images"])
    print(f"{'class':28s} {'train':>6s} {'(lab)':>6s} {'(dup)':>6s} {'val':>5s} {'(lab)':>6s} {'test':>5s}")
    for c in CLASSES:
        k = counts[c]
        print(f"{c:28s} {k['train_total']:6d} {k['train_lab']:6d} {k['train_dup_copies']:6d} "
              f"{k['val_total']:5d} {k['val_lab']:6d} {k['test_field_total']:5d}")
    print(dict(Counter(r["split"] for r in plan)))
    print("DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["inventory", "hash", "plan", "copy", "report"])
    parser.add_argument("--budget", type=float, default=150, help="seconds before a resumable stage pauses")
    args = parser.parse_args()
    if not ROOT.is_dir():
        raise SystemExit(f"Field data folder not found: {ROOT}. Set FIELD_DATA_DIR to its path.")
    REPORT.mkdir(exist_ok=True)
    {"inventory": inventory, "hash": hash_stage, "plan": plan, "copy": copy_stage, "report": report}[args.stage](args)
