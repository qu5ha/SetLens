from __future__ import annotations

from typing import Any

import numpy as np

OOD_K = 5
OOD_Z_GLOBAL_THRESHOLD = 1.9
OOD_Z_CLASS_THRESHOLD = 2.2
OOD_MIN_COSINE_DIST = 0.05
OOD_SCORE_MIN = 0.78
OOD_SCORE_MAX = 0.92


def _robust_z(values: np.ndarray) -> np.ndarray:
    """Standardize distances using MAD as primary scale; fall back to std/epsilon only on degenerate MAD."""
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    if mad >= 1e-6:
        scale = 1.4826 * mad
    else:
        std = float(np.std(values))
        scale = std if std >= 1e-6 else 1e-6
    return (values - med) / scale


def detect_ood(
    records: list[dict[str, Any]],
    id_to_idx: dict[int, int],
    embeddings: np.ndarray,
    extractor_name: str,
    k: int = OOD_K,
    z_global_threshold: float = OOD_Z_GLOBAL_THRESHOLD,
    z_class_threshold: float = OOD_Z_CLASS_THRESHOLD,
) -> list[tuple[int, str, float, str, dict[str, Any]]]:
    """
    Deep k-NN OOD detector on L2-normalized embeddings.
    Flags samples far from both the entire dataset (z_global) and their assigned class (z_class).
    """
    subset = [r for r in records if r["id"] in id_to_idx]
    n = len(subset)
    if n < 3:
        return []

    ix = [id_to_idx[r["id"]] for r in subset]
    mat = embeddings[ix].astype(np.float32, copy=False)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    emb_norm = mat / np.maximum(norms, 1e-8)

    # Cosine distance matrix with self-distances masked out so k-th NN excludes the item itself.
    dist_matrix = np.clip(1.0 - (emb_norm @ emb_norm.T), 0.0, 2.0)
    np.fill_diagonal(dist_matrix, np.inf)

    k_global = min(k, n - 1)
    d_global = np.partition(dist_matrix, k_global - 1, axis=1)[:, k_global - 1]
    z_global = _robust_z(d_global)

    by_class: dict[str, list[int]] = {}
    for pos, rec in enumerate(subset):
        by_class.setdefault(rec["class_name"], []).append(pos)

    detections: list[tuple[int, str, float, str, dict[str, Any]]] = []
    for cls in sorted(by_class):
        cls_positions = by_class[cls]
        if len(cls_positions) < 3:
            continue

        cls_idx = np.array(cls_positions, dtype=np.int64)
        cls_dist = dist_matrix[np.ix_(cls_idx, cls_idx)]
        k_cls = min(k, len(cls_positions) - 1)
        d_class = np.partition(cls_dist, k_cls - 1, axis=1)[:, k_cls - 1]
        z_class = _robust_z(d_class)

        for local_i, global_i in enumerate(cls_positions):
            dg = float(d_global[global_i])
            dc = float(d_class[local_i])
            zg = float(z_global[global_i])
            zc = float(z_class[local_i])
            # Ignore near-identical neighbors (cosine similarity > 0.95) even if a tight class has tiny MAD.
            if (
                dg >= OOD_MIN_COSINE_DIST
                and dc >= OOD_MIN_COSINE_DIST
                and zg >= z_global_threshold
                and zc >= z_class_threshold
            ):
                excess = 0.5 * (zg - z_global_threshold) + 0.5 * (zc - z_class_threshold)
                score = float(min(OOD_SCORE_MAX, max(OOD_SCORE_MIN, OOD_SCORE_MIN + 0.04 * excess)))
                rec = subset[global_i]
                reason = (
                    f"Изображение вне тематики датасета: далеко от всех классов "
                    f"(z_global={zg:.1f}, z_class={zc:.1f})"
                )
                detections.append(
                    (
                        rec["id"],
                        "ood",
                        score,
                        reason,
                        {
                            "method": "Deep k-NN OOD",
                            "extractor": extractor_name,
                            "k": k_cls,
                            "k_global": k_global,
                            "d_global": round(dg, 4),
                            "d_class": round(dc, 4),
                            "z_global": round(zg, 2),
                            "z_class": round(zc, 2),
                            "ood_score": round(score, 4),
                        },
                    )
                )

    return detections
