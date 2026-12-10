"""Generate a crisp, high-resolution real-photo demo dataset from TensorFlow Flowers
(240 real photos ~400px, 4 visually distinct classes: daisy, dandelion, roses, sunflowers)
with 12 controlled label flips, 1 cross-class duplicate, and 1 corrupt file.
"""
from __future__ import annotations

import io
import json
import random
import shutil
import tarfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "demo_dataset"
TRAIN = ROOT / "train"
TAR_PATH = Path(
    r"C:\Users\qq\.gemini\antigravity\brain\163d9468-fd33-4bcf-9b03-b2d0bd922407\scratch\flower_photos.tgz"
)

SELECTED = ["daisy", "dandelion", "roses", "sunflowers"]
FLIP_TARGET = {
    "daisy": "sunflowers",
    "dandelion": "roses",
    "roses": "daisy",
    "sunflowers": "dandelion",
}


def build_flowers_demo(tar_path: Path = TAR_PATH, per_class: int = 60, flips_per_class: int = 3) -> None:
    if not tar_path.is_file():
        raise FileNotFoundError(f"flower_photos.tgz not found at {tar_path}")

    rng = random.Random(42)
    members_by_cls: dict[str, list[tarfile.TarInfo]] = {c: [] for c in SELECTED}

    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.lower().endswith(".jpg"):
                continue
            parts = Path(m.name).parts
            if len(parts) >= 3 and parts[-2] in members_by_cls:
                members_by_cls[parts[-2]].append(m)

        buckets: dict[str, list[bytes]] = {c: [] for c in SELECTED}
        for cls_name in SELECTED:
            cands = sorted(members_by_cls[cls_name], key=lambda x: x.name)
            rng.shuffle(cands)
            for m in cands:
                if len(buckets[cls_name]) >= per_class:
                    break
                f = tf.extractfile(m)
                if f is None:
                    continue
                raw = f.read()
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        im.load()
                        if min(im.size) < 160:
                            continue
                        rgb = im.convert("RGB")
                        rgb.thumbnail((420, 420), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        rgb.save(buf, format="JPEG", quality=92)
                        buckets[cls_name].append(buf.getvalue())
                except Exception:
                    continue
            if len(buckets[cls_name]) < per_class:
                raise RuntimeError(f"Only got {len(buckets[cls_name])}/{per_class} for {cls_name}")

    if ROOT.exists():
        shutil.rmtree(ROOT)
    for cls_name in SELECTED:
        (TRAIN / cls_name).mkdir(parents=True, exist_ok=True)

    ground_truth = {
        "source": "TensorFlow Flowers (4 crisp high-res real photo classes, ~400px)",
        "per_class": per_class,
        "flipped_files": [],
        "duplicate_file": None,
        "corrupt_file": None,
    }

    for true_cls, raw_list in buckets.items():
        flip_indices = set(rng.sample(range(len(raw_list)), flips_per_class))
        for idx, raw in enumerate(raw_list):
            assigned_cls = FLIP_TARGET[true_cls] if idx in flip_indices else true_cls
            stem = true_cls.rstrip("s") if true_cls.endswith("s") else true_cls
            fname = f"{stem}_{idx + 1:02d}.jpg"
            out = TRAIN / assigned_cls / fname
            out.write_bytes(raw)
            if idx in flip_indices:
                ground_truth["flipped_files"].append(
                    {
                        "file_path": out.relative_to(ROOT).as_posix(),
                        "true_class": true_cls,
                        "assigned_class": assigned_cls,
                    }
                )

    # Cross-class exact duplicate (SHA-256)
    src_dup = sorted((TRAIN / "sunflowers").glob("sunflower_*.jpg"))[0]
    dst_dup = TRAIN / "roses" / "duplicate_from_sunflowers.jpg"
    dst_dup.write_bytes(src_dup.read_bytes())
    ground_truth["duplicate_file"] = dst_dup.relative_to(ROOT).as_posix()

    # Corrupt file
    corrupt = TRAIN / "daisy" / "damaged_sample.jpg"
    corrupt.write_bytes(b"not-a-valid-jpeg-stream")
    ground_truth["corrupt_file"] = corrupt.relative_to(ROOT).as_posix()

    (ROOT / "ground_truth.json").write_text(
        json.dumps(ground_truth, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Crisp Flowers demo dataset created at {ROOT}: "
        f"{per_class * len(SELECTED)} photos ({len(ground_truth['flipped_files'])} flipped labels), "
        f"1 cross-class duplicate, 1 corrupt file."
    )


if __name__ == "__main__":
    build_flowers_demo()
