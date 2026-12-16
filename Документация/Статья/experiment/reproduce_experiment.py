import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import cleanlab
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores

SCRATCH = Path(r"C:\Users\qq\.gemini\antigravity\brain\163d9468-fd33-4bcf-9b03-b2d0bd922407\scratch")
CACHE_PATH = SCRATCH / "data" / "cifar10_resnet18_96.npz"
OUT_JSON = SCRATCH / "experiment_results_v2.json"

# CIFAR-10 class indices:
# 0: airplane, 1: automobile, 2: bird, 3: cat, 4: deer, 5: dog, 6: frog, 7: horse, 8: ship, 9: truck
ASYM_MAP = {
    0: 2, 2: 0,  # airplane <-> bird
    1: 9, 9: 1,  # automobile <-> truck
    3: 5, 5: 3,  # cat <-> dog
    4: 7, 7: 4,  # deer <-> horse
    6: 8, 8: 6,  # frog <-> ship
}


def inject_symmetric_flips(y_true: np.ndarray, ratio: float, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    k = int(round(n * ratio))
    y_noisy = y_true.copy()
    mask = np.zeros(n, dtype=bool)
    if k == 0:
        return y_noisy, mask
    num_classes = int(y_true.max()) + 1
    chosen = rng.choice(n, size=k, replace=False)
    for idx in chosen:
        orig = int(y_true[idx])
        choices = [c for c in range(num_classes) if c != orig]
        y_noisy[idx] = int(rng.choice(choices))
        mask[idx] = True
    return y_noisy, mask


def inject_asymmetric_flips(y_true: np.ndarray, ratio: float, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    k = int(round(n * ratio))
    y_noisy = y_true.copy()
    mask = np.zeros(n, dtype=bool)
    chosen = rng.choice(n, size=k, replace=False)
    for idx in chosen:
        y_noisy[idx] = ASYM_MAP[int(y_true[idx])]
        mask[idx] = True
    return y_noisy, mask


def eval_detection(poisoned_mask: np.ndarray, flagged_mask: np.ndarray, suspicion_scores: np.ndarray | None = None) -> dict:
    tp = int(np.sum(flagged_mask & poisoned_mask))
    fp = int(np.sum(flagged_mask & ~poisoned_mask))
    fn = int(np.sum(~flagged_mask & poisoned_mask))
    tn = int(np.sum(~flagged_mask & ~poisoned_mask))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    out = {
        "flagged_count": int(flagged_mask.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fpr": round(fpr, 4),
    }
    if poisoned_mask.sum() > 0:
        prec, rec, f1, _ = precision_recall_fscore_support(
            poisoned_mask, flagged_mask, average="binary", zero_division=0
        )
        out.update({
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
        })
        if suspicion_scores is not None:
            pr_auc = float(average_precision_score(poisoned_mask, suspicion_scores))
            roc_auc = float(roc_auc_score(poisoned_mask, suspicion_scores))
            k = int(poisoned_mask.sum())
            top_k = np.argsort(-suspicion_scores)[:k]
            prec_at_k = float(poisoned_mask[top_k].mean())
            out.update({
                "pr_auc": round(pr_auc, 4),
                "roc_auc": round(roc_auc, 4),
                "precision_at_k": round(prec_at_k, 4),
            })
    return out


def make_pipe(C: float = 0.1):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=C, random_state=42)),
    ])


def main():
    d = np.load(CACHE_PATH)
    X_train, y_train_clean = d["X_train"], d["y_train"]
    X_test, y_test = d["X_test"], d["y_test"]
    extract_sec = float(d["extract_sec"])

    C_val = 0.1
    results = {
        "dataset": "CIFAR-10",
        "train_size": int(len(y_train_clean)),
        "test_size": int(len(y_test)),
        "num_classes": 10,
        "feature_extractor": "torchvision ResNet18 (ImageNet weights, Resize 96x96, 512-d)",
        "classifier": f"StandardScaler + LogisticRegression(max_iter=1000, C={C_val})",
        "cv_folds": 5,
        "cleanlab_version": cleanlab.__version__,
        "seed": 42,
        "feature_extraction_sec": round(extract_sec, 2),
        "scenarios": [],
    }

    configs = [
        ("symmetric_0", "symmetric", 0.0, "oof"),
        ("symmetric_5", "symmetric", 0.05, "oof"),
        ("symmetric_10", "symmetric", 0.10, "oof"),
        ("symmetric_20", "symmetric", 0.20, "oof"),
        ("asymmetric_10", "asymmetric", 0.10, "oof"),
        ("symmetric_10_insample", "symmetric", 0.10, "insample"),
    ]

    for name, mode, ratio, scheme in configs:
        print(f"\n=== Scenario: {name} ({mode}, {int(ratio*100)}%, {scheme}) ===", flush=True)
        if mode == "symmetric":
            y_noisy, poisoned_mask = inject_symmetric_flips(y_train_clean, ratio, seed=42)
        else:
            y_noisy, poisoned_mask = inject_asymmetric_flips(y_train_clean, ratio, seed=42)

        t0 = time.perf_counter()
        if scheme == "oof":
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            pred_probs = cross_val_predict(make_pipe(C_val), X_train, y_noisy, cv=cv, method="predict_proba", n_jobs=5)
        else:
            p_in = make_pipe(C_val)
            p_in.fit(X_train, y_noisy)
            pred_probs = p_in.predict_proba(X_train)
        prob_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        ranked_idx = find_label_issues(
            labels=y_noisy,
            pred_probs=pred_probs,
            filter_by="prune_by_noise_rate",
            return_indices_ranked_by="self_confidence",
        )
        q_scores = get_label_quality_scores(
            labels=y_noisy,
            pred_probs=pred_probs,
            method="self_confidence",
        )
        cl_sec = time.perf_counter() - t1

        cl_mask = np.zeros(len(y_noisy), dtype=bool)
        cl_mask[ranked_idx] = True

        # Naive disagreement baseline: argmax(pred_probs) != y_noisy
        naive_mask = pred_probs.argmax(axis=1) != y_noisy

        cl_metrics = eval_detection(poisoned_mask, cl_mask, suspicion_scores=1.0 - q_scores)
        naive_metrics = eval_detection(poisoned_mask, naive_mask)

        # Independent test evaluation
        pipe_before = make_pipe(C_val)
        pipe_before.fit(X_train, y_noisy)
        test_acc_before = float(accuracy_score(y_test, pipe_before.predict(X_test)))

        pipe_after = make_pipe(C_val)
        pipe_after.fit(X_train[~cl_mask], y_noisy[~cl_mask])
        test_acc_after = float(accuracy_score(y_test, pipe_after.predict(X_test)))

        # Selective audit simulation: removing only confirmed poisoned samples from top-K (oracle audit of top-K)
        if poisoned_mask.sum() > 0:
            k = int(poisoned_mask.sum())
            top_k = np.argsort(q_scores)[:k]
            audit_remove = np.zeros(len(y_noisy), dtype=bool)
            audit_remove[top_k] = poisoned_mask[top_k]  # human confirms only true flips in top-K
            pipe_audit = make_pipe(C_val)
            pipe_audit.fit(X_train[~audit_remove], y_noisy[~audit_remove])
            test_acc_after_audit = round(float(accuracy_score(y_test, pipe_audit.predict(X_test))), 4)
        else:
            test_acc_after_audit = round(test_acc_before, 4)

        entry = {
            "name": name,
            "mode": mode,
            "poison_ratio": ratio,
            "scheme": scheme,
            "poison_count": int(poisoned_mask.sum()),
            "prob_sec": round(prob_sec, 2),
            "cleanlab_sec": round(cl_sec, 2),
            "cleanlab": cl_metrics,
            "naive_disagreement": naive_metrics,
            "test_acc_before": round(test_acc_before, 4),
            "test_acc_after_blind_prune": round(test_acc_after, 4),
            "test_acc_after_topk_audit": test_acc_after_audit,
        }
        print(json.dumps(entry, ensure_ascii=False, indent=2), flush=True)
        results["scenarios"].append(entry)

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved v2 results to:", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
