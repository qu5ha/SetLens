from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
MODEL_NAME_ONNX = "resnet18_onnx_224"
MODEL_NAME_FALLBACK = "pixel_fallback_544"

_session_lock = threading.Lock()
_cached_session = None
_cached_session_path: Path | None = None


def bundle_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[1]


def get_onnx_model_path() -> Path:
    candidates = [
        bundle_root() / "models" / "resnet18_features.onnx",
        Path(__file__).resolve().parents[1] / "models" / "resnet18_features.onnx",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def is_onnx_available() -> bool:
    return ort is not None and get_onnx_model_path().is_file()


def _get_session():
    global _cached_session, _cached_session_path
    model_path = get_onnx_model_path()
    if ort is None or not model_path.is_file():
        return None
    with _session_lock:
        if _cached_session is None or _cached_session_path != model_path:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            _cached_session = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _cached_session_path = model_path
        return _cached_session


def preprocess_image_onnx(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        # Standard ImageNet preprocessing: Resize shortest side to 256 + CenterCrop(224)
        w, h = im.size
        if w <= h:
            new_w = 256
            new_h = max(256, int(round(h * 256.0 / max(1, w))))
        else:
            new_h = 256
            new_w = max(256, int(round(w * 256.0 / max(1, h))))
        im = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
        left = (new_w - 224) // 2
        top = (new_h - 224) // 2
        im = im.crop((left, top, left + 224, top + 224))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        return (chw - IMAGENET_MEAN) / IMAGENET_STD


def fallback_descriptor(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        hist = np.concatenate(
            [np.histogram(np.asarray(im)[:, :, c], bins=16, range=(0, 256), density=True)[0] for c in range(3)]
        )
        tiny = np.asarray(im.resize((12, 12), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1) / 255.0
        gray = np.asarray(im.convert("L").resize((8, 8)), dtype=np.float32).reshape(-1) / 255.0
        return np.concatenate([hist, tiny, gray]).astype(np.float32)


def extract_embeddings(
    items: list[tuple[int, Path, str]],
    cache_lookup: Callable[[list[str], str], dict[str, np.ndarray]],
    cache_store: Callable[[list[tuple[str, str, np.ndarray]]], None],
    on_progress: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    batch_size: int = 32,
) -> tuple[list[int], np.ndarray, str]:
    """
    Extract feature vectors for (image_id, path, file_hash) tuples.
    Returns (valid_image_ids, matrix_float32, model_name).
    """
    session = _get_session()
    model_name = MODEL_NAME_ONNX if session is not None else MODEL_NAME_FALLBACK

    hashes = [h for _, _, h in items if h]
    cached = cache_lookup(hashes, model_name)

    vectors_by_id: dict[int, np.ndarray] = {}
    missing: list[tuple[int, Path, str]] = []
    for image_id, path, fhash in items:
        if fhash and fhash in cached:
            vectors_by_id[image_id] = cached[fhash]
        else:
            missing.append((image_id, path, fhash))

    total = len(items)
    done = len(vectors_by_id)
    if on_progress:
        on_progress(done, total)

    if missing:
        if session is not None:
            input_name = session.get_inputs()[0].name
            for start in range(0, len(missing), batch_size):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Анализ отменён пользователем")
                chunk = missing[start : start + batch_size]
                batch_tensors: list[np.ndarray] = []
                batch_meta: list[tuple[int, str]] = []
                for image_id, path, fhash in chunk:
                    try:
                        batch_tensors.append(preprocess_image_onnx(path))
                        batch_meta.append((image_id, fhash))
                    except Exception:
                        continue
                if batch_tensors:
                    x_batch = np.stack(batch_tensors, axis=0).astype(np.float32)
                    emb_batch = session.run(None, {input_name: x_batch})[0].astype(np.float32)
                    to_store: list[tuple[str, str, np.ndarray]] = []
                    for (image_id, fhash), vec in zip(batch_meta, emb_batch):
                        vectors_by_id[image_id] = vec
                        if fhash:
                            to_store.append((fhash, model_name, vec))
                    if to_store:
                        cache_store(to_store)
                done += len(chunk)
                if on_progress:
                    on_progress(min(done, total), total)
        else:
            to_store_fb: list[tuple[str, str, np.ndarray]] = []
            for image_id, path, fhash in missing:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Анализ отменён пользователем")
                try:
                    vec = fallback_descriptor(path)
                    vectors_by_id[image_id] = vec
                    if fhash:
                        to_store_fb.append((fhash, model_name, vec))
                except Exception:
                    pass
                done += 1
                if on_progress:
                    on_progress(min(done, total), total)
            if to_store_fb:
                cache_store(to_store_fb)

    ordered_ids: list[int] = []
    ordered_vecs: list[np.ndarray] = []
    for image_id, _, _ in items:
        if image_id in vectors_by_id:
            ordered_ids.append(image_id)
            ordered_vecs.append(vectors_by_id[image_id])

    if not ordered_vecs:
        return [], np.empty((0, 1), dtype=np.float32), model_name
    return ordered_ids, np.vstack(ordered_vecs).astype(np.float32), model_name
