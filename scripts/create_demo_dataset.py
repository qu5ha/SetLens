"""Generate a realistic demo dataset from CIFAR-10 photos (200 images, 4 classes)
with controlled label flips, a cross-class duplicate, and a corrupt file.
Falls back to synthetic generation only if CIFAR-10 parquet is unavailable.
"""
from __future__ import annotations

import io
import json
import random
import shutil
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "demo_dataset"
TRAIN = ROOT / "train"
PARQUET_CANDIDATES = [
    Path(r"C:\Users\qq\.gemini\antigravity\brain\163d9468-fd33-4bcf-9b03-b2d0bd922407\scratch\data\test-00000-of-00001.parquet"),
    Path(r"C:\Users\qq\.gemini\antigravity\brain\163d9468-fd33-4bcf-9b03-b2d0bd922407\scratch\data\train-00000-of-00001.parquet"),
]

# CIFAR-10 indices: 0=airplane, 1=automobile, 3=cat, 5=dog
SELECTED = {
    0: "airplanes",
    1: "automobiles",
    3: "cats",
    5: "dogs",
}
FLIP_TARGET = {
    "airplanes": "cats",
    "automobiles": "dogs",
    "cats": "airplanes",
    "dogs": "automobiles",
}


def build_from_cifar_parquet(parquet_path: Path, per_class: int = 50, flips_per_class: int = 3) -> None:
    import pyarrow.parquet as pq

    if ROOT.exists():
        shutil.rmtree(ROOT)
    for cls_name in SELECTED.values():
        (TRAIN / cls_name).mkdir(parents=True, exist_ok=True)

    tbl = pq.read_table(parquet_path)
    imgs = tbl["img"].to_pylist()
    labels = tbl["label"].to_pylist()

    rng = random.Random(42)
    buckets: dict[str, list[bytes]] = {name: [] for name in SELECTED.values()}
    for item, lbl in zip(imgs, labels):
        if lbl in SELECTED:
            cls_name = SELECTED[lbl]
            if len(buckets[cls_name]) < per_class:
                buckets[cls_name].append(item["bytes"])
        if all(len(v) >= per_class for v in buckets.values()):
            break

    ground_truth = {
        "source": "CIFAR-10 (subset of 4 visually distinct classes)",
        "per_class": per_class,
        "flipped_files": [],
        "duplicate_file": None,
        "corrupt_file": None,
    }

    for true_cls, raw_list in buckets.items():
        flip_indices = set(rng.sample(range(len(raw_list)), flips_per_class))
        for idx, raw in enumerate(raw_list):
            assigned_cls = FLIP_TARGET[true_cls] if idx in flip_indices else true_cls
            im = Image.open(io.BytesIO(raw)).convert("RGB").resize((128, 128), Image.Resampling.BICUBIC)
            fname = f"{true_cls[:-1]}_{idx + 1:02d}.jpg"
            out = TRAIN / assigned_cls / fname
            im.save(out, quality=92)
            if idx in flip_indices:
                ground_truth["flipped_files"].append(
                    {
                        "file_path": out.relative_to(ROOT).as_posix(),
                        "true_class": true_cls,
                        "assigned_class": assigned_cls,
                    }
                )

    # Cross-class exact duplicate (SHA-256)
    src_dup = TRAIN / "cats" / "cat_01.jpg"
    if not src_dup.exists():
        src_dup = sorted((TRAIN / "cats").glob("*.jpg"))[0]
    dst_dup = TRAIN / "dogs" / "duplicate_from_cats.jpg"
    dst_dup.write_bytes(src_dup.read_bytes())
    ground_truth["duplicate_file"] = dst_dup.relative_to(ROOT).as_posix()

    # Corrupt file
    corrupt = TRAIN / "airplanes" / "damaged_sample.jpg"
    corrupt.write_bytes(b"not-a-valid-jpeg-stream")
    ground_truth["corrupt_file"] = corrupt.relative_to(ROOT).as_posix()

    (ROOT / "ground_truth.json").write_text(json.dumps(ground_truth, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Realistic CIFAR-10 demo dataset created at {ROOT}: "
        f"{per_class * len(SELECTED)} photos ({len(ground_truth['flipped_files'])} flipped labels), "
        f"1 cross-class duplicate, 1 corrupt file."
    )


def main():
    for cand in PARQUET_CANDIDATES:
        if cand.is_file():
            build_from_cifar_parquet(cand)
            return
    raise FileNotFoundError("CIFAR-10 parquet source not found; run article/experiment/reproduce_experiment.py first.")


if __name__ == "__main__":
    main()
