from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import sqlite3
import sys
import threading
import time
import uuid
import zipfile
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from backend.features import (
    MODEL_NAME_ONNX,
    bundle_root,
    extract_embeddings,
    is_onnx_available,
)
from backend.ood import detect_ood

APP_VERSION = "0.3.2"
ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = bundle_root()
DIST_DIR = BUNDLE_ROOT / "dist"


def _default_data_dir() -> Path:
    env_dir = os.environ.get("SETLENS_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if getattr(sys, "frozen", False):
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "SetLens"
    return ROOT / ".setlens"


DATA_DIR = _default_data_dir()
DB_PATH = DATA_DIR / "setlens.sqlite3"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DETECTOR_WEIGHTS = {
    "integrity": 0.60,
    "ood": 0.60,
    "label_quality": 0.55,
    "visual_anomaly": 0.30,
    "duplicates": 0.15,
}
ALLOWED_DETECTORS = {"label_quality", "ood", "visual_anomaly", "duplicates"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="SetLens API", version=APP_VERSION, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

run_jobs: dict[str, dict[str, Any]] = {}
run_cancel_events: dict[str, threading.Event] = {}
job_lock = threading.Lock()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cx = sqlite3.connect(DB_PATH, timeout=30)
    cx.row_factory = sqlite3.Row
    cx.execute("PRAGMA foreign_keys=ON")
    try:
        yield cx
        cx.commit()
    except Exception:
        cx.rollback()
        raise
    finally:
        cx.close()


def _find_demo_dataset() -> Path | None:
    for candidate in (ROOT / "demo_dataset", BUNDLE_ROOT / "demo_dataset"):
        if candidate.is_dir():
            return candidate.resolve()
    return None


def init_db() -> None:
    with db() as cx:
        cx.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects(
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                dataset_path TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS images(
                id INTEGER PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                file_path TEXT NOT NULL,
                file_name TEXT NOT NULL,
                class_name TEXT NOT NULL,
                file_hash TEXT,
                size INTEGER,
                width INTEGER,
                height INTEGER,
                validation_status TEXT NOT NULL,
                UNIQUE(project_id, file_path)
            );
            CREATE TABLE IF NOT EXISTS scan_issues(
                id INTEGER PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                issue_type TEXT NOT NULL,
                item_path TEXT NOT NULL,
                detail TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS embeddings(
                file_hash TEXT NOT NULL,
                model_name TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY(file_hash, model_name)
            );
            CREATE TABLE IF NOT EXISTS runs(
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                configuration TEXT NOT NULL,
                processed_count INTEGER DEFAULT 0,
                findings_count INTEGER DEFAULT 0,
                duration REAL DEFAULT 0,
                error TEXT
            );
            CREATE TABLE IF NOT EXISTS detections(
                id INTEGER PRIMARY KEY,
                image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
                run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                detector_name TEXT NOT NULL,
                score REAL NOT NULL,
                reason TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS reviews(
                id INTEGER PRIMARY KEY,
                image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
                detection_id INTEGER REFERENCES detections(id) ON DELETE SET NULL,
                status TEXT NOT NULL,
                reason TEXT,
                comment TEXT,
                reviewed_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_images_project ON images(project_id);
            CREATE INDEX IF NOT EXISTS idx_det_run ON detections(run_id);
            CREATE INDEX IF NOT EXISTS idx_det_image ON detections(image_id);
            CREATE INDEX IF NOT EXISTS idx_reviews_image ON reviews(image_id);
            CREATE INDEX IF NOT EXISTS idx_scan_issues_project ON scan_issues(project_id);
            """
        )
        if not cx.execute("SELECT 1 FROM projects LIMIT 1").fetchone():
            demo = _find_demo_dataset()
            if demo is not None:
                cx.execute(
                    "INSERT INTO projects VALUES(?,?,?,?,?)",
                    (str(uuid.uuid4()), "Демонстрационный набор", str(demo), now(), now()),
                )


def rows(query: str, args: tuple = ()) -> list[dict]:
    with db() as cx:
        return [dict(r) for r in cx.execute(query, args).fetchall()]


def _cache_lookup(hashes: list[str], model_name: str) -> dict[str, np.ndarray]:
    if not hashes:
        return {}
    unique = list(dict.fromkeys(hashes))
    found: dict[str, np.ndarray] = {}
    with db() as cx:
        for i in range(0, len(unique), 400):
            chunk = unique[i : i + 400]
            placeholders = ",".join("?" for _ in chunk)
            recs = cx.execute(
                f"SELECT file_hash, dim, vector FROM embeddings WHERE model_name=? AND file_hash IN ({placeholders})",
                (model_name, *chunk),
            ).fetchall()
            for r in recs:
                vec = np.frombuffer(r["vector"], dtype=np.float32).copy()
                if len(vec) == r["dim"]:
                    found[r["file_hash"]] = vec
    return found


def _cache_store(entries: list[tuple[str, str, np.ndarray]]) -> None:
    if not entries:
        return
    with db() as cx:
        cx.executemany(
            "INSERT OR REPLACE INTO embeddings(file_hash, model_name, dim, vector) VALUES(?,?,?,?)",
            [(h, m, int(v.shape[0]), v.astype(np.float32).tobytes()) for h, m, v in entries],
        )


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    dataset_path: str | None = None


class ReviewIn(BaseModel):
    status: str
    reason: str | None = None
    comment: str | None = None


class AnalysisIn(BaseModel):
    detectors: list[str] = ["label_quality", "ood", "visual_anomaly", "duplicates"]
    contamination: float = Field(default=0.05, ge=0.005, le=0.5)
    cv_folds: int = Field(default=5, ge=2, le=10)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "app": "SetLens",
        "version": APP_VERSION,
        "data_dir": str(DATA_DIR),
        "onnx_ready": is_onnx_available(),
    }


@app.get("/api/projects")
def list_projects():
    return rows(
        """
        SELECT p.*,
          (SELECT COUNT(*) FROM images i WHERE i.project_id=p.id) image_count,
          (SELECT COUNT(*) FROM runs r WHERE r.project_id=p.id) run_count,
          (SELECT COUNT(*) FROM images i
           WHERE i.project_id=p.id
             AND EXISTS (
               SELECT 1 FROM detections d
               WHERE d.image_id=i.id
                 AND d.run_id=(SELECT r.id FROM runs r WHERE r.project_id=p.id AND r.status='completed' ORDER BY r.started_at DESC LIMIT 1)
             )
             AND COALESCE((SELECT rv.status FROM reviews rv WHERE rv.image_id=i.id ORDER BY rv.reviewed_at DESC, rv.id DESC LIMIT 1), 'pending') = 'pending'
          ) pending_reviews
        FROM projects p
        ORDER BY p.updated_at DESC
        """
    )


@app.post("/api/projects")
def create_project(data: ProjectIn):
    pid = str(uuid.uuid4())
    with db() as cx:
        cx.execute(
            "INSERT INTO projects VALUES(?,?,?,?,?)",
            (pid, data.name.strip(), data.dataset_path, now(), now()),
        )
    return rows("SELECT * FROM projects WHERE id=?", (pid,))[0]


@app.patch("/api/projects/{pid}")
def update_project(pid: str, data: ProjectIn):
    with db() as cx:
        cur = cx.execute(
            "UPDATE projects SET name=?, dataset_path=?, updated_at=? WHERE id=?",
            (data.name.strip(), data.dataset_path, now(), pid),
        )
        if not cur.rowcount:
            raise HTTPException(404, "Проект не найден")
    return rows("SELECT * FROM projects WHERE id=?", (pid,))[0]


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    with db() as cx:
        cur = cx.execute("DELETE FROM projects WHERE id=?", (pid,))
        if not cur.rowcount:
            raise HTTPException(404, "Проект не найден")
    return {"deleted": True}


def get_project(pid: str) -> dict:
    p = rows("SELECT * FROM projects WHERE id=?", (pid,))
    if not p:
        raise HTTPException(404, "Проект не найден")
    return p[0]


def _parse_csv_manifest(
    manifest: Path, dataset_root: Path
) -> tuple[list[tuple[Path, str, str]], list[dict[str, str]]]:
    base_dir = manifest.parent.resolve()
    root_resolved = dataset_root.resolve()
    manifest_label = manifest.relative_to(dataset_root).as_posix()
    issues: list[dict[str, str]] = []
    entries: list[tuple[Path, str, str]] = []
    seen_rel: set[str] = set()

    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(stream, dialect=dialect)
        fields = {str(name).strip().lower(): name for name in (reader.fieldnames or [])}
        path_key = next((fields[k] for k in ("image_path", "filepath", "path", "file_path") if k in fields), None)
        label_key = next((fields[k] for k in ("label", "class", "class_name", "category") if k in fields), None)
        if not path_key or not label_key:
            raise HTTPException(400, f"В {manifest_label} ожидаются столбцы image_path и label")
        for line, row in enumerate(reader, start=2):
            rel = str(row.get(path_key, "")).strip()
            cls = str(row.get(label_key, "")).strip()
            if not rel or not cls:
                issues.append({"issue_type": "csv_row", "item_path": f"{manifest_label}:{line}", "detail": "Пустой путь или метка класса"})
                continue
            candidate = (base_dir / rel).resolve()
            if not candidate.is_relative_to(base_dir) or not candidate.is_relative_to(root_resolved):
                raise HTTPException(400, f"Путь за пределами датасета в {manifest_label}, строка {line}")
            norm_rel = candidate.relative_to(root_resolved).as_posix()
            if norm_rel in seen_rel:
                issues.append({"issue_type": "csv_duplicate", "item_path": norm_rel, "detail": f"Повторяющаяся запись в {manifest_label} (строка {line})"})
                continue
            seen_rel.add(norm_rel)
            if not candidate.is_file():
                entries.append((candidate, norm_rel, cls))
                issues.append({"issue_type": "missing_file", "item_path": norm_rel, "detail": f"Файл из {manifest_label} не найден на диске"})
                continue
            if candidate.suffix.lower() not in IMAGE_EXTS:
                issues.append({"issue_type": "unsupported_format", "item_path": norm_rel, "detail": f"Неподдерживаемый формат ({candidate.suffix or 'без расширения'})"})
                continue
            entries.append((candidate, norm_rel, cls))
    return entries, issues


def discover_images_detailed(dataset: Path) -> tuple[list[tuple[Path, str, str]], list[dict[str, str]]]:
    if not dataset.exists() or not dataset.is_dir():
        raise HTTPException(400, "Укажите существующую папку датасета")

    root_resolved = dataset.resolve()
    manifest = dataset / "labels.csv"
    if manifest.is_file():
        return _parse_csv_manifest(manifest, dataset)

    entries: list[tuple[Path, str, str]] = []
    issues: list[dict[str, str]] = []

    # Support composite folders that mix class-folder datasets and nested CSV-manifest datasets
    nested_manifests = sorted(p for p in dataset.rglob("labels.csv") if p.is_file())
    csv_managed_dirs: list[Path] = []
    for nm in nested_manifests:
        nm_dir = nm.parent.resolve()
        if any(nm_dir.is_relative_to(parent) for parent in csv_managed_dirs):
            continue
        csv_managed_dirs.append(nm_dir)
        sub_entries, sub_issues = _parse_csv_manifest(nm, dataset)
        entries.extend(sub_entries)
        issues.extend(sub_issues)

    def _under_csv_dir(path: Path) -> bool:
        if not csv_managed_dirs:
            return False
        rp = path.resolve()
        return any(rp.is_relative_to(d) for d in csv_managed_dirs)

    # Check for empty class subdirectories (excluding CSV-managed subtrees)
    for d in sorted(dataset.rglob("*")):
        if not d.is_dir() or _under_csv_dir(d):
            continue
        rel_d = d.relative_to(dataset).as_posix()
        if d.name.lower() in {"train", "test", "val", "valid", "validation"}:
            continue
        has_sub_files = any(p.is_file() for p in d.rglob("*"))
        if not has_sub_files:
            issues.append({"issue_type": "empty_class", "item_path": rel_d, "detail": "Пустая папка класса (нет файлов)"})

    for f in sorted(dataset.rglob("*")):
        if not f.is_file() or _under_csv_dir(f):
            continue
        rel = f.resolve().relative_to(root_resolved).as_posix()
        if f.name.lower() in {"ground_truth.json", "setlens_export.json", "readme.md", "thumbs.db", ".ds_store"}:
            continue
        if f.suffix.lower() not in IMAGE_EXTS:
            issues.append({"issue_type": "unsupported_format", "item_path": rel, "detail": f"Пропущен неподдерживаемый файл ({f.suffix or 'без расширения'})"})
            continue
        parts = Path(rel).parts
        cls = parts[-2] if len(parts) > 1 else "Без класса"
        if cls.lower() in {"train", "test", "val", "valid", "validation"} and len(parts) > 2:
            cls = parts[-2]
        entries.append((f, rel, cls))
    return entries, issues


def discover_images(dataset: Path):
    entries, _ = discover_images_detailed(dataset)
    return entries


def fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@app.post("/api/projects/{pid}/scan")
def scan_dataset(pid: str):
    project = get_project(pid)
    if not project.get("dataset_path"):
        raise HTTPException(400, "Сначала укажите путь к датасету")
    dataset = Path(project["dataset_path"]).expanduser().resolve()
    items, issues = discover_images_detailed(dataset)
    if not items:
        raise HTTPException(400, "В указанной папке не найдены изображения поддерживаемых форматов")

    seen: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    missing_paths = {iss["item_path"] for iss in issues if iss["issue_type"] == "missing_file"}
    current_paths = {rel for _, rel, _ in items}
    with db() as cx:
        existing = {
            r["file_path"]: r["id"]
            for r in cx.execute("SELECT id, file_path FROM images WHERE project_id=?", (pid,)).fetchall()
        }
        removed_ids = [iid for old_rel, iid in existing.items() if old_rel not in current_paths]
        for i in range(0, len(removed_ids), 400):
            chunk = removed_ids[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            cx.execute(f"DELETE FROM images WHERE id IN ({ph})", tuple(chunk))

        cx.execute("DELETE FROM scan_issues WHERE project_id=?", (pid,))
        for f, rel, cls in items:
            status = "valid"
            exists_on_disk = f.is_file()
            size = f.stat().st_size if exists_on_disk else 0
            width = height = None
            digest = None
            if not exists_on_disk:
                status = "corrupt"
                digest = hashlib.sha256(rel.encode()).hexdigest()
                if rel not in missing_paths:
                    issues.append({"issue_type": "missing_file", "item_path": rel, "detail": "Файл отсутствует на диске"})
            else:
                try:
                    digest = fingerprint(f)
                    with Image.open(f) as im:
                        im.verify()
                    with Image.open(f) as im:
                        width, height = im.size
                    if digest in seen:
                        status = "duplicate"
                    else:
                        seen[digest] = rel
                except Exception as ex:
                    status = "corrupt"
                    digest = digest or hashlib.sha256(rel.encode()).hexdigest()
                    issues.append({"issue_type": "corrupt_file", "item_path": rel, "detail": f"Ошибка декодирования: {str(ex)[:120]}"})

            if rel in existing:
                cx.execute(
                    """
                    UPDATE images
                    SET file_name=?, class_name=?, file_hash=?, size=?, width=?, height=?, validation_status=?
                    WHERE id=?
                    """,
                    (f.name, cls, digest, size, width, height, status, existing[rel]),
                )
            else:
                cx.execute(
                    "INSERT INTO images(project_id,file_path,file_name,class_name,file_hash,size,width,height,validation_status) VALUES(?,?,?,?,?,?,?,?,?)",
                    (pid, rel, f.name, cls, digest, size, width, height, status),
                )
            records.append({"path": rel, "class": cls, "status": status})
        for iss in issues:
            cx.execute(
                "INSERT INTO scan_issues(project_id, issue_type, item_path, detail) VALUES(?,?,?,?)",
                (pid, iss["issue_type"], iss["item_path"], iss["detail"]),
            )
        cx.execute("UPDATE projects SET updated_at=? WHERE id=?", (now(), pid))

    class_counts = {c: sum(r["class"] == c for r in records) for c in sorted({r["class"] for r in records})}
    imbalance_warning = _compute_imbalance_warning(class_counts)
    return {
        "project_id": pid,
        "dataset_path": str(dataset),
        "total": len(items),
        "valid": sum(r["status"] == "valid" for r in records),
        "duplicates": sum(r["status"] == "duplicate" for r in records),
        "corrupt": sum(r["status"] == "corrupt" for r in records),
        "skipped": sum(i["issue_type"] == "unsupported_format" for i in issues),
        "empty_classes": sum(i["issue_type"] == "empty_class" for i in issues),
        "classes": len(class_counts),
        "class_counts": class_counts,
        "imbalance_warning": imbalance_warning,
        "issues": issues[:200],
        "records": records[:500],
    }


def _compute_imbalance_warning(class_counts: dict[str, int]) -> str | None:
    if not class_counts:
        return None
    counts = list(class_counts.values())
    lo, hi = min(counts), max(counts)
    warnings: list[str] = []
    if lo < 5:
        warnings.append(f"В минимальном классе менее 5 файлов ({lo}) — кросс-валидация будет адаптирована.")
    if lo > 0 and hi / lo >= 3.0:
        warnings.append(f"Выраженный дисбаланс классов: соотношение {hi}:{lo} ({hi/lo:.1f}×).")
    return " ".join(warnings) if warnings else None


@app.get("/api/projects/{pid}/summary")
def summary(pid: str):
    p = get_project(pid)
    with db() as cx:
        image = cx.execute(
            "SELECT COUNT(*) total, COUNT(DISTINCT class_name) classes, "
            "SUM(validation_status='valid') valid_count, "
            "SUM(validation_status='corrupt') corrupt, "
            "SUM(validation_status='duplicate') duplicates "
            "FROM images WHERE project_id=?",
            (pid,),
        ).fetchone()
        last_completed = cx.execute(
            "SELECT id FROM runs WHERE project_id=? AND status='completed' ORDER BY started_at DESC LIMIT 1",
            (pid,),
        ).fetchone()
        last_completed_id = last_completed["id"] if last_completed else None
        findings = (
            cx.execute(
                "SELECT COUNT(DISTINCT d.image_id) n FROM detections d WHERE d.run_id=?",
                (last_completed_id,),
            ).fetchone()[0]
            if last_completed_id
            else 0
        )
        reviews = cx.execute(
            """
            SELECT COUNT(*) total,
              SUM(status='confirmed') confirmed,
              SUM(status='rejected') rejected,
              SUM(status='deferred') deferred,
              SUM(status='pending') pending
            FROM images i
            JOIN reviews rv ON rv.id=(
              SELECT rvi.id FROM reviews rvi
              WHERE rvi.image_id=i.id
              ORDER BY rvi.reviewed_at DESC, rvi.id DESC LIMIT 1
            )
            WHERE i.project_id=?
            """,
            (pid,),
        ).fetchone()
        last = cx.execute("SELECT * FROM runs WHERE project_id=? ORDER BY started_at DESC LIMIT 1", (pid,)).fetchone()
        cls_rows = cx.execute(
            "SELECT class_name, COUNT(*) n FROM images WHERE project_id=? GROUP BY class_name ORDER BY n DESC, class_name",
            (pid,),
        ).fetchall()
        scan_issues = [
            dict(r)
            for r in cx.execute(
                "SELECT issue_type, item_path, detail FROM scan_issues WHERE project_id=? ORDER BY id LIMIT 100",
                (pid,),
            ).fetchall()
        ]
    class_counts = {r["class_name"]: r["n"] for r in cls_rows}
    return {
        "project": p,
        "images": dict(image),
        "class_counts": class_counts,
        "imbalance_warning": _compute_imbalance_warning(class_counts),
        "scan_issues": scan_issues,
        "findings": findings,
        "reviews": dict(reviews),
        "last_run": dict(last) if last else None,
    }


def _update_job(run_id: str, **kwargs: Any) -> None:
    with job_lock:
        if run_id in run_jobs:
            run_jobs[run_id].update(**kwargs)


def analyze_job(pid: str, run_id: str, config: dict[str, Any], cancel_event: threading.Event) -> None:
    start = time.monotonic()
    try:
        p = get_project(pid)
        base = Path(p["dataset_path"]).expanduser().resolve()
        images = rows("SELECT * FROM images WHERE project_id=?", (pid,))
        # Valid + duplicate images with valid content can all be embedded; skip corrupt files
        usable = [r for r in images if r["validation_status"] in ("valid", "duplicate")]
        valid_only = [r for r in images if r["validation_status"] == "valid"]
        if not valid_only:
            raise ValueError("Нет целых изображений для анализа. Сначала выполните проверку датасета.")

        detectors = config["detectors"]
        need_embeddings = any(d in detectors for d in ("label_quality", "visual_anomaly", "ood"))
        detections: list[tuple[int, str, float, str, dict[str, Any]]] = []
        extractor_name = "none"
        cv_folds_used = 0

        id_to_idx: dict[int, int] = {}
        X = np.empty((0, 1), dtype=np.float32)
        given_prob_by_id: dict[int, float] = {}

        if need_embeddings:
            _update_job(run_id, stage="Извлечение визуальных признаков (ResNet18 ONNX 224×224)", progress=5)
            items_for_emb = [
                (r["id"], (base / r["file_path"]).resolve(), r["file_hash"] or "")
                for r in usable
            ]

            def on_emb_progress(done: int, total: int):
                pct = 5 + int(45 * done / max(1, total))
                _update_job(run_id, progress=pct, processed=done)

            feat_ids, X, extractor_name = extract_embeddings(
                items_for_emb,
                cache_lookup=_cache_lookup,
                cache_store=_cache_store,
                on_progress=on_emb_progress,
                cancel_event=cancel_event,
            )
            id_to_idx = {iid: i for i, iid in enumerate(feat_ids)}

        if cancel_event.is_set():
            raise InterruptedError("Анализ отменён пользователем")

        # 0. File integrity defects (corrupt / unreadable / missing files get top priority 100% risk for auditor triage)
        for r in images:
            if r["validation_status"] == "corrupt":
                exists_disk = (base / r["file_path"]).is_file()
                reason_c = (
                    "Повреждённый файл: ошибка декодирования изображения (Pillow)"
                    if exists_disk
                    else "Файл из манифеста отсутствует на диске"
                )
                detections.append(
                    (
                        r["id"],
                        "integrity",
                        1.0,
                        reason_c,
                        {"method": "Pillow Integrity Check", "exists": exists_disk},
                    )
                )

        # 1. Confident Learning (Cleanlab) + Stratified K-Fold OOF on L2-normalized ResNet18 embeddings
        if "label_quality" in detectors and len(id_to_idx) >= 4:
            subset = [r for r in usable if r["id"] in id_to_idx]
            classes = sorted({r["class_name"] for r in subset})
            if len(classes) >= 2:
                cls_to_id = {c: idx for idx, c in enumerate(classes)}
                y = np.array([cls_to_id[r["class_name"]] for r in subset], dtype=np.int64)
                counts = np.bincount(y, minlength=len(classes))
                min_count = int(counts.min())
                if min_count >= 2:
                    n_splits = min(int(config.get("cv_folds", 5)), min_count)
                    cv_folds_used = n_splits
                    _update_job(run_id, stage=f"{n_splits}-кратная стратифицированная кросс-валидация", progress=56)

                    ix = [id_to_idx[r["id"]] for r in subset]
                    X_sub = X[ix]
                    pipe = Pipeline(
                        [
                            ("norm", Normalizer(norm="l2")),
                            ("clf", LogisticRegression(max_iter=1000, C=5.0, random_state=42)),
                        ]
                    )
                    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                    pred_probs = cross_val_predict(pipe, X_sub, y, cv=cv, method="predict_proba", n_jobs=1)

                    for pos_i, rec_i in enumerate(subset):
                        given_prob_by_id[rec_i["id"]] = float(pred_probs[pos_i, y[pos_i]])

                    if cancel_event.is_set():
                        raise InterruptedError("Анализ отменён пользователем")

                    _update_job(run_id, stage="Аудит Confident Learning (Cleanlab)", progress=72)
                    quality_scores = get_label_quality_scores(
                        labels=y,
                        pred_probs=pred_probs,
                        method="self_confidence",
                    )
                    issue_indices = find_label_issues(
                        labels=y,
                        pred_probs=pred_probs,
                        filter_by="both",
                        return_indices_ranked_by="self_confidence",
                        n_jobs=1,
                    )
                    for pos in issue_indices:
                        idx_pos = int(pos)
                        rec = subset[idx_pos]
                        probs = pred_probs[idx_pos]
                        given_cls = rec["class_name"]
                        given_prob = float(probs[y[idx_pos]])
                        pred_id = int(np.argmax(probs))
                        pred_cls = classes[pred_id]
                        pred_prob = float(probs[pred_id])
                        sc = float(quality_scores[idx_pos])
                        suspicion = float(max(0.0, min(1.0, 1.0 - sc)))
                        if pred_cls != given_cls:
                            reason = (
                                f"Метка в датасете: «{given_cls}» ({given_prob*100:.0f} %), "
                                f"модель относит к «{pred_cls}» ({pred_prob*100:.0f} %)"
                            )
                        else:
                            reason = (
                                f"Низкая уверенность модели в метке «{given_cls}» ({given_prob*100:.0f} %); "
                                "требуется выборочная проверка"
                            )
                        detections.append(
                            (
                                rec["id"],
                                "label_quality",
                                suspicion,
                                reason,
                                {
                                    "method": "Confident Learning (Cleanlab)",
                                    "extractor": extractor_name,
                                    "cv_folds": n_splits,
                                    "self_confidence": round(sc, 4),
                                    "given_label": given_cls,
                                    "given_prob": round(given_prob, 4),
                                    "predicted_label": pred_cls,
                                    "predicted_prob": round(pred_prob, 4),
                                },
                            )
                        )

        if cancel_event.is_set():
            raise InterruptedError("Анализ отменён пользователем")

        # 2. Class-wise visual anomalies (Isolation Forest on L2-normalized ResNet18 embeddings)
        # Uses robust z-score gating so clean homogeneous classes do not generate false 100% alerts.
        if "visual_anomaly" in detectors and len(id_to_idx) >= 4:
            _update_job(run_id, stage="Поиск визуальных аномалий (Isolation Forest)", progress=82)
            for cls in sorted({r["class_name"] for r in valid_only}):
                if cancel_event.is_set():
                    raise InterruptedError("Анализ отменён пользователем")
                subset = [r for r in valid_only if r["class_name"] == cls and r["id"] in id_to_idx]
                if len(subset) < 6:
                    continue
                ix = [id_to_idx[r["id"]] for r in subset]
                mat = X[ix]
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                mat_norm = mat / np.maximum(norms, 1e-8)
                cont = min(float(config["contamination"]), max(1.0 / len(subset), 0.01))
                cont = min(cont, 0.49)
                model = IsolationForest(n_estimators=100, contamination=cont, random_state=17, n_jobs=1).fit(mat_norm)
                raw_scores = -model.score_samples(mat_norm)
                med = float(np.median(raw_scores))
                mad = float(np.median(np.abs(raw_scores - med)))
                scale = max(1.4826 * mad, float(np.std(raw_scores)), 1e-6)
                z_scores = (raw_scores - med) / scale
                preds = model.predict(mat_norm)
                for r, z, pred in zip(subset, z_scores, preds):
                    if pred == -1 and z >= 2.2:
                        # Cap visual_anomaly below explicit label flips (max 0.78)
                        anom_score = float(min(0.78, max(0.45, 0.45 + 0.11 * (float(z) - 2.2))))
                        detections.append(
                            (
                                r["id"],
                                "visual_anomaly",
                                anom_score,
                                f"Изображение статистически выбивается из типичных примеров класса «{cls}» (z={float(z):.1f})",
                                {
                                    "method": "Isolation Forest",
                                    "extractor": extractor_name,
                                    "z_score": round(float(z), 2),
                                    "anomaly_score": round(anom_score, 4),
                                },
                            )
                        )

        if cancel_event.is_set():
            raise InterruptedError("Анализ отменён пользователем")

        # 2.5. Out-of-distribution detection (Deep k-NN OOD on L2-normalized ResNet18 embeddings)
        if "ood" in detectors and len(id_to_idx) >= 3:
            _update_job(run_id, stage="Поиск чужеродных изображений (Deep k-NN OOD)", progress=86)
            detections.extend(detect_ood(valid_only, id_to_idx, X, extractor_name))

        if cancel_event.is_set():
            raise InterruptedError("Анализ отменён пользователем")

        # 3. Exact duplicate detection via SHA-256 (with OOF-aware anchor selection for cross-class duplicates)
        if "duplicates" in detectors:
            _update_job(run_id, stage="Проверка полных дубликатов (SHA-256)", progress=91)
            groups: dict[str, list[dict]] = {}
            for r in images:
                if r["file_hash"] and r["validation_status"] != "corrupt":
                    groups.setdefault(r["file_hash"], []).append(r)
            for grp in groups.values():
                if len(grp) > 1:
                    is_cross_class = len({r["class_name"] for r in grp}) > 1
                    if is_cross_class and any(r["id"] in given_prob_by_id for r in grp):
                        # Keep the copy whose assigned class matches model OOF prediction best as anchor
                        ordered = sorted(
                            grp,
                            key=lambda r: (given_prob_by_id.get(r["id"], -1.0), r["file_path"]),
                            reverse=True,
                        )
                        anchor = ordered[0]
                        flagged_dups = ordered[1:]
                    elif is_cross_class:
                        # No OOF scores available: flag all conflicting copies for auditor review
                        ordered = sorted(grp, key=lambda r: r["file_path"])
                        for idx_d, r in enumerate(ordered):
                            other = ordered[1] if idx_d == 0 else ordered[0]
                            detections.append(
                                (
                                    r["id"],
                                    "duplicates",
                                    0.95,
                                    f"Кросс-классовый дубликат (SHA-256): совпадает с файлом в классе «{other['class_name']}» ({other['file_path']})",
                                    {
                                        "duplicate_of": other["file_path"],
                                        "duplicate_of_class": other["class_name"],
                                        "cross_class": True,
                                    },
                                )
                            )
                        continue
                    else:
                        ordered = sorted(grp, key=lambda r: r["file_path"])
                        anchor = ordered[0]
                        flagged_dups = ordered[1:]

                    for r in flagged_dups:
                        cross_class = r["class_name"] != anchor["class_name"]
                        if cross_class:
                            reason = f"Кросс-классовый дубликат (SHA-256) файла из класса «{anchor['class_name']}»: {anchor['file_path']}"
                            score = 1.0
                        else:
                            reason = f"Точный дубликат файла (SHA-256): {anchor['file_path']}"
                            score = 0.85
                        detections.append(
                            (
                                r["id"],
                                "duplicates",
                                score,
                                reason,
                                {
                                    "duplicate_of": anchor["file_path"],
                                    "duplicate_of_class": anchor["class_name"],
                                    "cross_class": cross_class,
                                },
                            )
                        )

        _update_job(run_id, stage="Сохранение результатов", progress=96)
        enriched_config = {
            **config,
            "extractor": extractor_name,
            "cv_folds_used": cv_folds_used,
            "weights": DETECTOR_WEIGHTS,
        }
        with db() as cx:
            for image_id, detector, score, reason, metadata in detections:
                cx.execute(
                    "INSERT INTO detections(image_id,run_id,detector_name,score,reason,metadata) VALUES(?,?,?,?,?,?)",
                    (image_id, run_id, detector, max(0.0, min(1.0, score)), reason, json.dumps(metadata, ensure_ascii=False)),
                )
            duration = time.monotonic() - start
            findings_unique = len({d[0] for d in detections})
            cx.execute(
                "UPDATE runs SET status='completed',finished_at=?,configuration=?,processed_count=?,findings_count=?,duration=? WHERE id=?",
                (now(), json.dumps(enriched_config, ensure_ascii=False), len(images), findings_unique, duration, run_id),
            )
            for image_id in {d[0] for d in detections}:
                last_rev = cx.execute(
                    "SELECT status FROM reviews WHERE image_id=? ORDER BY reviewed_at DESC, id DESC LIMIT 1",
                    (image_id,),
                ).fetchone()
                if last_rev is None:
                    cx.execute("INSERT INTO reviews(image_id,status,reviewed_at) VALUES(?,'pending',?)", (image_id, now()))

        _update_job(
            run_id,
            status="completed",
            stage="Готово",
            progress=100,
            processed=len(images),
            findings=findings_unique,
            findings_count=findings_unique,
            duration=duration,
        )
    except InterruptedError as exc:
        duration = time.monotonic() - start
        with db() as cx:
            cx.execute(
                "UPDATE runs SET status='cancelled',finished_at=?,duration=?,error=? WHERE id=?",
                (now(), duration, str(exc), run_id),
            )
        _update_job(run_id, status="cancelled", stage="Отменено", error=str(exc), duration=duration)
    except Exception as exc:
        duration = time.monotonic() - start
        with db() as cx:
            cx.execute(
                "UPDATE runs SET status='failed',finished_at=?,duration=?,error=? WHERE id=?",
                (now(), duration, str(exc), run_id),
            )
        _update_job(run_id, status="failed", stage="Ошибка", error=str(exc), duration=duration)
    finally:
        with job_lock:
            run_cancel_events.pop(run_id, None)


@app.post("/api/projects/{pid}/analyze")
def start_analysis(pid: str, data: AnalysisIn):
    get_project(pid)
    if not data.detectors or any(x not in ALLOWED_DETECTORS for x in data.detectors):
        raise HTTPException(400, "Выбран неизвестный метод анализа")
    rid = str(uuid.uuid4())
    config = data.model_dump()
    with db() as cx:
        cx.execute(
            "INSERT INTO runs(id,project_id,started_at,status,configuration) VALUES(?,?,?,'queued',?)",
            (rid, pid, now(), json.dumps(config, ensure_ascii=False)),
        )
    image_count = rows("SELECT COUNT(*) n FROM images WHERE project_id=?", (pid,))[0]["n"]
    cancel_event = threading.Event()
    with job_lock:
        run_cancel_events[rid] = cancel_event
        run_jobs[rid] = {
            "id": rid,
            "status": "queued",
            "stage": "В очереди",
            "progress": 0,
            "processed": 0,
            "processed_count": image_count,
            "findings": 0,
            "findings_count": 0,
        }

    def worker():
        with db() as cx:
            cx.execute("UPDATE runs SET status='running' WHERE id=?", (rid,))
        _update_job(rid, status="running", stage="Подготовка")
        analyze_job(pid, rid, config, cancel_event)

    threading.Thread(target=worker, daemon=True).start()
    return {"id": rid, "status": "queued"}


@app.post("/api/runs/{rid}/cancel")
def cancel_run(rid: str):
    result = rows("SELECT * FROM runs WHERE id=?", (rid,))
    if not result:
        raise HTTPException(404, "Запуск не найден")
    with job_lock:
        ev = run_cancel_events.get(rid)
    if ev is None:
        return {"id": rid, "status": result[0]["status"], "cancelled": False}
    ev.set()
    _update_job(rid, stage="Остановка…")
    return {"id": rid, "status": "cancelling", "cancelled": True}


@app.get("/api/runs/{rid}")
def get_run(rid: str):
    result = rows("SELECT * FROM runs WHERE id=?", (rid,))
    if not result:
        raise HTTPException(404, "Запуск не найден")
    with job_lock:
        runtime = dict(run_jobs.get(rid, {}))
    return {**result[0], **runtime, "configuration": json.loads(result[0]["configuration"])}


@app.get("/api/projects/{pid}/runs")
def project_runs(pid: str):
    get_project(pid)
    return rows("SELECT * FROM runs WHERE project_id=? ORDER BY started_at DESC", (pid,))


def _query_images(
    pid: str,
    q: str = "",
    detector: str = "",
    status: str = "",
    class_name: str = "",
    limit: int = 2000,
    offset: int = 0,
) -> tuple[list[dict], int]:
    get_project(pid)
    params: list[Any] = [pid]
    where = "i.project_id=?"
    if q:
        where += " AND (i.file_name LIKE ? OR i.class_name LIKE ? OR i.file_path LIKE ?)"
        params += [f"%{q}%"] * 3
    if class_name:
        where += " AND i.class_name=?"
        params.append(class_name)
    if detector:
        where += " AND d.detector_name=?"
        params.append(detector)
    if status:
        where += " AND (rv.status=? OR i.validation_status=?)"
        params.extend([status, status])

    base_from = f"""
      FROM images i
      LEFT JOIN detections d
        ON d.image_id=i.id
       AND d.run_id=(SELECT r.id FROM runs r WHERE r.project_id=i.project_id AND r.status='completed' ORDER BY r.started_at DESC LIMIT 1)
      LEFT JOIN reviews rv
        ON rv.id=(SELECT rvi.id FROM reviews rvi WHERE rvi.image_id=i.id ORDER BY rvi.reviewed_at DESC, rvi.id DESC LIMIT 1)
      WHERE {where}
    """
    total = rows(f"SELECT COUNT(DISTINCT i.id) n {base_from}", tuple(params))[0]["n"]

    page_params = [*params, min(max(limit, 1), 10000), max(offset, 0)]
    items = rows(
        f"""
        SELECT i.*,
          CASE
            WHEN MAX(CASE WHEN d.detector_name='ood' THEN d.score END) IS NOT NULL THEN
              MAX(
                COALESCE(
                  SUM(CASE d.detector_name WHEN 'integrity' THEN d.score*0.60 WHEN 'ood' THEN d.score*0.60 WHEN 'label_quality' THEN d.score*0.55 WHEN 'visual_anomaly' THEN d.score*0.30 WHEN 'duplicates' THEN d.score*0.15 ELSE 0 END)
                    / NULLIF(SUM(CASE d.detector_name WHEN 'integrity' THEN 0.60 WHEN 'ood' THEN 0.60 WHEN 'label_quality' THEN 0.55 WHEN 'visual_anomaly' THEN 0.30 WHEN 'duplicates' THEN 0.15 ELSE 0 END), 0),
                  0
                ),
                MAX(CASE WHEN d.detector_name='ood' THEN d.score END)
              )
            ELSE
              SUM(CASE d.detector_name WHEN 'integrity' THEN d.score*0.60 WHEN 'ood' THEN d.score*0.60 WHEN 'label_quality' THEN d.score*0.55 WHEN 'visual_anomaly' THEN d.score*0.30 WHEN 'duplicates' THEN d.score*0.15 ELSE 0 END)
                / NULLIF(SUM(CASE d.detector_name WHEN 'integrity' THEN 0.60 WHEN 'ood' THEN 0.60 WHEN 'label_quality' THEN 0.55 WHEN 'visual_anomaly' THEN 0.30 WHEN 'duplicates' THEN 0.15 ELSE 0 END), 0)
          END risk,
          GROUP_CONCAT(DISTINCT d.detector_name) detectors,
          GROUP_CONCAT(DISTINCT d.reason) reasons,
          rv.status review_status,
          rv.reason review_reason,
          rv.comment review_comment,
          rv.reviewed_at
        {base_from}
        GROUP BY i.id
        ORDER BY COALESCE(risk, -1) DESC, i.file_name
        LIMIT ? OFFSET ?
        """,
        tuple(page_params),
    )

    # Enrich with structured per-detector details (predicted_label, probabilities, etc.) for latest completed run
    if items:
        item_ids = [it["id"] for it in items]
        det_map: dict[int, list[dict]] = {}
        with db() as cx:
            last_run = cx.execute(
                "SELECT id FROM runs WHERE project_id=? AND status='completed' ORDER BY started_at DESC LIMIT 1",
                (pid,),
            ).fetchone()
            if last_run:
                rid = last_run["id"]
                for i in range(0, len(item_ids), 400):
                    chunk = item_ids[i : i + 400]
                    ph = ",".join("?" for _ in chunk)
                    for dr in cx.execute(
                        f"SELECT image_id, detector_name, score, reason, metadata FROM detections WHERE run_id=? AND image_id IN ({ph}) ORDER BY score DESC",
                        (rid, *chunk),
                    ).fetchall():
                        meta = {}
                        try:
                            meta = json.loads(dr["metadata"] or "{}")
                        except Exception:
                            pass
                        det_map.setdefault(dr["image_id"], []).append(
                            {
                                "detector_name": dr["detector_name"],
                                "score": dr["score"],
                                "reason": dr["reason"],
                                "metadata": meta,
                            }
                        )
        for it in items:
            details = det_map.get(it["id"], [])
            it["detections_detail"] = details
            it["reasons_list"] = [d["reason"] for d in details]
            lq = next((d for d in details if d["detector_name"] == "label_quality"), None)
            if lq and lq["metadata"]:
                it["predicted_label"] = lq["metadata"].get("predicted_label")
                it["predicted_prob"] = lq["metadata"].get("predicted_prob")
                it["given_prob"] = lq["metadata"].get("given_prob")
                it["self_confidence"] = lq["metadata"].get("self_confidence")
            else:
                it["predicted_label"] = None
                it["predicted_prob"] = None
                it["given_prob"] = None
                it["self_confidence"] = None
            ood = next((d for d in details if d["detector_name"] == "ood"), None)
            if ood:
                ood_meta = ood.get("metadata") or {}
                it["is_ood"] = True
                it["ood_score"] = ood.get("score")
                it["ood_z_global"] = ood_meta.get("z_global")
                it["ood_z_class"] = ood_meta.get("z_class")
            else:
                it["is_ood"] = False
                it["ood_score"] = None
                it["ood_z_global"] = None
                it["ood_z_class"] = None

    return items, total


@app.get("/api/projects/{pid}/images")
def get_images(pid: str, q: str = "", detector: str = "", status: str = "", limit: int = 2000, offset: int = 0):
    items, _ = _query_images(pid, q=q, detector=detector, status=status, limit=limit, offset=offset)
    return items


@app.get("/api/projects/{pid}/images/paged")
def get_images_paged(
    pid: str,
    q: str = "",
    detector: str = "",
    status: str = "",
    class_name: str = "",
    limit: int = 200,
    offset: int = 0,
):
    items, total = _query_images(pid, q=q, detector=detector, status=status, class_name=class_name, limit=limit, offset=offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@app.get("/api/projects/{pid}/control-sample")
def control_sample(pid: str, size: int = 12, seed: int = 42):
    """Return a deterministic random sample of valid unflagged images for independent audit of false negatives."""
    get_project(pid)
    unflagged = rows(
        """
        SELECT i.*,
          NULL risk,
          NULL detectors,
          NULL reasons,
          rv.status review_status,
          rv.reason review_reason,
          rv.comment review_comment,
          rv.reviewed_at
        FROM images i
        LEFT JOIN reviews rv
          ON rv.id=(SELECT rvi.id FROM reviews rvi WHERE rvi.image_id=i.id ORDER BY rvi.reviewed_at DESC, rvi.id DESC LIMIT 1)
        WHERE i.project_id=?
          AND i.validation_status='valid'
          AND NOT EXISTS (
            SELECT 1 FROM detections d
            WHERE d.image_id=i.id
              AND d.run_id=(SELECT r.id FROM runs r WHERE r.project_id=i.project_id AND r.status='completed' ORDER BY r.started_at DESC LIMIT 1)
          )
        ORDER BY i.id
        """,
        (pid,),
    )
    rng = random.Random(seed)
    k = min(max(size, 1), len(unflagged))
    sample = rng.sample(unflagged, k) if k > 0 else []
    for it in sample:
        it["detections_detail"] = []
        it["reasons_list"] = []
        it["predicted_label"] = None
        it["predicted_prob"] = None
        it["given_prob"] = None
        it["self_confidence"] = None
        it["is_ood"] = False
        it["ood_score"] = None
        it["ood_z_global"] = None
        it["ood_z_class"] = None
    return {"total_unflagged": len(unflagged), "seed": seed, "items": sample}


@app.get("/api/images/{image_id}/preview")
def preview(image_id: int, w: int = 1200):
    found = rows(
        "SELECT i.file_path, p.dataset_path FROM images i JOIN projects p ON p.id=i.project_id WHERE i.id=?",
        (image_id,),
    )
    if not found:
        raise HTTPException(404, "Изображение не найдено")
    root = Path(found[0]["dataset_path"]).resolve()
    file = (root / found[0]["file_path"]).resolve()
    if not file.is_relative_to(root) or not file.exists():
        raise HTTPException(404, "Файл недоступен")
    max_w = min(max(int(w), 96), 1600)
    max_h = max(96, int(max_w * 0.8))
    quality = 82 if max_w <= 420 else 88
    try:
        with Image.open(file) as raw_im:
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
            im.thumbnail((max_w, max_h), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=300"},
        )
    except Exception:
        raise HTTPException(422, "Не удалось открыть изображение")


@app.get("/api/images/{image_id}/detections")
def image_detections(image_id: int):
    return rows(
        "SELECT d.*, r.started_at FROM detections d JOIN runs r ON r.id=d.run_id WHERE d.image_id=? ORDER BY d.score DESC",
        (image_id,),
    )


@app.post("/api/images/{image_id}/review")
def review_image(image_id: int, data: ReviewIn):
    allowed = {"confirmed", "rejected", "changed_reason", "deferred"}
    if data.status not in allowed:
        raise HTTPException(400, "Некорректный статус проверки")
    with db() as cx:
        if not cx.execute("SELECT 1 FROM images WHERE id=?", (image_id,)).fetchone():
            raise HTTPException(404, "Изображение не найдено")
        latest = cx.execute("SELECT id FROM detections WHERE image_id=? ORDER BY rowid DESC LIMIT 1", (image_id,)).fetchone()
        cx.execute(
            "INSERT INTO reviews(image_id,detection_id,status,reason,comment,reviewed_at) VALUES(?,?,?,?,?,?)",
            (image_id, latest["id"] if latest else None, data.status, data.reason, data.comment, now()),
        )
    return {"saved": True, "image_id": image_id, "status": data.status}


@app.get("/api/projects/{pid}/report.csv")
def report_csv(pid: str):
    get_project(pid)
    data, _ = _query_images(pid, limit=10000)
    buf = io.StringIO()
    fields = [
        "file_path",
        "class_name",
        "validation_status",
        "risk",
        "is_ood",
        "ood_score",
        "ood_z_global",
        "ood_z_class",
        "predicted_label",
        "self_confidence",
        "detectors",
        "reasons",
        "review_status",
        "review_reason",
        "review_comment",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(data)
    raw = ("\ufeff" + buf.getvalue()).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(raw),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="setlens-{pid[:8]}.csv"'},
    )


@app.get("/api/projects/{pid}/report.pdf")
def report_pdf(pid: str):
    stats = summary(pid)
    all_items, _ = _query_images(pid, limit=5000)
    flagged_items = [it for it in all_items if it.get("risk") is not None or it.get("validation_status") != "valid"]

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf"
    bold_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arialbd.ttf"
    if font_path.exists():
        if "SetLensArial" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("SetLensArial", str(font_path)))
        if bold_path.exists() and "SetLensArialBold" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("SetLensArialBold", str(bold_path)))
        regular = "SetLensArial"
        bold = "SetLensArialBold" if bold_path.exists() else regular
    else:
        regular = bold = "Helvetica"

    # Header banner
    c.setFillColorRGB(0.06, 0.08, 0.12)
    c.rect(0, h - 76, w, 76, fill=1, stroke=0)
    c.setFillColorRGB(0.23, 0.51, 0.96)
    c.rect(0, h - 78, w, 2, fill=1, stroke=0)
    c.setFillColorRGB(0.96, 0.97, 0.99)
    c.setFont(bold, 16)
    c.drawString(42, h - 34, f"SetLens {APP_VERSION} — Отчёт аудита датасета")
    c.setFont(regular, 9.5)
    c.setFillColorRGB(0.68, 0.73, 0.82)
    c.drawString(42, h - 54, f"Проект: {stats['project']['name']}   |   Сформирован: {now()[:19].replace('T', ' ')} UTC")

    y = h - 104
    c.setFillColorRGB(0.10, 0.12, 0.16)
    c.setFont(bold, 11.5)
    c.drawString(42, y, "1. Сводка проекта и целостности")
    y -= 18
    c.setFont(regular, 9.5)
    summary_lines = [
        f"Путь к датасету (Read-Only): {stats['project'].get('dataset_path') or 'не задан'}",
        f"Всего файлов: {stats['images']['total'] or 0}  |  Валидных: {stats['images']['valid_count'] or 0}  |  Классов: {stats['images']['classes'] or 0}",
        f"Повреждённых / нечитаемых: {stats['images']['corrupt'] or 0}  |  Полных дубликатов (SHA-256): {stats['images']['duplicates'] or 0}",
        f"Обнаружено подозрительных объектов: {stats['findings']}  |  Решения аудитора: "
        f"{stats['reviews']['confirmed'] or 0} подтверждено, {stats['reviews']['rejected'] or 0} отклонено, {stats['reviews']['deferred'] or 0} отложено",
    ]
    if stats.get("last_run"):
        lr = stats["last_run"]
        summary_lines.append(f"Последний анализ: {lr['started_at'][:19].replace('T', ' ')} ({lr['status']}, длительность {lr['duration']:.1f} с)")
    for line in summary_lines:
        c.drawString(42, y, line[:112])
        y -= 15

    # Class counts
    cls_counts = stats.get("class_counts") or {}
    if cls_counts:
        y -= 8
        c.setFont(bold, 11.5)
        c.drawString(42, y, "2. Распределение по классам")
        y -= 16
        c.setFont(regular, 9)
        cls_parts = [f"{k}: {v}" for k, v in cls_counts.items()]
        row_str = ""
        for part in cls_parts:
            cand = f"{row_str}   ·   {part}" if row_str else part
            if len(cand) > 105:
                c.drawString(42, y, row_str)
                y -= 13
                row_str = part
            else:
                row_str = cand
        if row_str:
            c.drawString(42, y, row_str)
            y -= 14

    if stats.get("imbalance_warning"):
        c.setFillColorRGB(0.72, 0.35, 0.05)
        c.drawString(42, y, f"Примечание: {stats['imbalance_warning'][:105]}")
        c.setFillColorRGB(0.10, 0.12, 0.16)
        y -= 15

    # Top suspicious / reviewed items table
    y -= 10
    c.setFont(bold, 11.5)
    c.drawString(42, y, f"3. Приоритетные сигналы аудита (показано {min(len(flagged_items), 35)} из {len(flagged_items)})")
    y -= 18

    status_ru = {
        "pending": "Ждёт решения",
        "confirmed": "Проблема (искл.)",
        "rejected": "В порядке",
        "deferred": "Отложено",
        "corrupt": "Повреждён",
        "duplicate": "Дубликат",
    }

    def draw_table_header(cur_y: float) -> float:
        c.setFillColorRGB(0.93, 0.94, 0.96)
        c.rect(42, cur_y - 4, w - 84, 16, fill=1, stroke=0)
        c.setFillColorRGB(0.15, 0.18, 0.24)
        c.setFont(bold, 8.5)
        c.drawString(46, cur_y, "№")
        c.drawString(66, cur_y, "Файл")
        c.drawString(245, cur_y, "Метка -> Прогноз OOF")
        c.drawString(420, cur_y, "Риск")
        c.drawString(468, cur_y, "Статус")
        return cur_y - 16

    if not flagged_items:
        c.setFont(regular, 9.5)
        c.drawString(42, y, "Подозрительных объектов не обнаружено.")
        y -= 16
    else:
        y = draw_table_header(y)
        c.setFont(regular, 8.5)
        for idx, it in enumerate(flagged_items[:35], start=1):
            if y < 68:
                c.showPage()
                y = h - 52
                y = draw_table_header(y)
                c.setFont(regular, 8.5)
            c.setFillColorRGB(0.12, 0.14, 0.18)
            fname = str(it.get("file_path") or it.get("file_name") or "")[-32:]
            cls_str = str(it.get("class_name") or "")
            pred_lbl = it.get("predicted_label")
            if it.get("is_ood"):
                cls_str = f"{cls_str} -> вне тематики (OOD)"
            elif pred_lbl and pred_lbl != cls_str:
                cls_str = f"{cls_str} -> {pred_lbl}"
            risk_val = it.get("risk")
            risk_str = f"{round(risk_val * 100)}%" if risk_val is not None else "—"
            st_key = it.get("review_status") or it.get("validation_status") or ""
            st_str = status_ru.get(st_key, st_key)

            c.drawString(46, y, str(idx))
            c.drawString(66, y, fname)
            c.drawString(245, y, cls_str[:30])
            c.drawString(420, y, risk_str)
            c.drawString(468, y, st_str[:18])
            y -= 13.5

    if y < 56:
        c.showPage()
        y = h - 52
    c.setFillColorRGB(0.42, 0.45, 0.52)
    c.setFont(regular, 8)
    c.drawString(42, 36, "Автоматические оценки указывают на признаки подозрительности для выборочной проверки оператором (Human-in-the-Loop).")
    c.drawString(42, 24, "Исходные файлы датасета не изменяются (режим Read-Only).")
    c.save()
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="setlens-{pid[:8]}.pdf"'},
    )


@app.get("/api/projects/{pid}/export.zip")
def export_dataset(pid: str, exclude: str = "confirmed"):
    project = get_project(pid)
    root = Path(project["dataset_path"]).resolve()
    if not root.is_dir():
        raise HTTPException(400, "Путь к датасету недоступен")
    if exclude not in {"confirmed", "confirmed_and_changed"}:
        raise HTTPException(400, "Некорректное правило экспорта")
    states = ["confirmed"] if exclude == "confirmed" else ["confirmed", "changed_reason"]
    ph = ",".join("?" for _ in states)
    # Exclude ONLY images whose LATEST review status is in `states`.
    with db() as cx:
        excluded = {
            r[0]
            for r in cx.execute(
                f"""
                SELECT i.file_path
                FROM images i
                JOIN reviews rv ON rv.id=(
                    SELECT rvi.id FROM reviews rvi
                    WHERE rvi.image_id=i.id
                    ORDER BY rvi.reviewed_at DESC, rvi.id DESC LIMIT 1
                )
                WHERE i.project_id=? AND rv.status IN ({ph})
                """,
                (pid, *states),
            )
        }
    stream = io.BytesIO()
    included_count = 0
    manifest_files = sorted(p for p in root.rglob("labels.csv") if p.is_file() and not p.is_symlink())
    manifest_rels = {p.relative_to(root).as_posix() for p in manifest_files}
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
        for f in root.rglob("*"):
            if f.is_file() and not f.is_symlink():
                rel = f.relative_to(root).as_posix()
                if rel in manifest_rels:
                    continue
                if rel not in excluded:
                    z.write(f, rel)
                    included_count += 1
        for manifest_src in manifest_files:
            manifest_rel = manifest_src.relative_to(root).as_posix()
            base_dir = manifest_src.parent.resolve()
            with manifest_src.open("r", encoding="utf-8-sig", newline="") as mf:
                sample = mf.read(4096)
                mf.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
                except csv.Error:
                    dialect = csv.excel
                reader = csv.DictReader(mf, dialect=dialect)
                fieldnames = list(reader.fieldnames or [])
                fields_map = {str(n).strip().lower(): n for n in fieldnames}
                path_key = next((fields_map[k] for k in ("image_path", "filepath", "path", "file_path") if k in fields_map), None)
                out_csv = io.StringIO()
                writer = csv.DictWriter(out_csv, fieldnames=fieldnames, dialect=dialect)
                writer.writeheader()
                for row in reader:
                    raw_val = str(row.get(path_key, "")).strip() if path_key else ""
                    if raw_val:
                        cand = (base_dir / raw_val).resolve()
                        rel_val = cand.relative_to(root).as_posix() if cand.is_relative_to(root) else Path(raw_val).as_posix()
                        if rel_val in excluded:
                            continue
                    writer.writerow(row)
                z.writestr(manifest_rel, out_csv.getvalue().encode("utf-8"))
                included_count += 1
        z.writestr(
            "setlens_export.json",
            json.dumps(
                {
                    "app": "SetLens",
                    "version": APP_VERSION,
                    "project": project["name"],
                    "excluded_review_statuses": states,
                    "included_count": included_count,
                    "excluded_count": len(excluded),
                    "excluded_files": sorted(excluded),
                    "created_at": now(),
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
    stream.seek(0)
    return StreamingResponse(
        stream,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="setlens-clean-{pid[:8]}.zip"'},
    )


@app.get("/api/projects/{pid}/modules")
def modules(pid: str):
    get_project(pid)
    onnx_ok = is_onnx_available()
    extractor_note = (
        "Эмбеддинги ResNet18 (ONNX Runtime, 512 признаков, кэш SQLite)"
        if onnx_ok
        else "Резервный дескриптор (файл models/resnet18_features.onnx не найден)"
    )
    return [
        {
            "id": "label_quality",
            "name": "Подмена меток (Confident Learning)",
            "version": "0.2",
            "state": "available",
            "description": f"5-кратная стратифицированная кросс-валидация (out-of-fold) и библиотека Cleanlab для выявления несоответствия изображения назначенному классу. {extractor_note}.",
            "limitations": "Ориентирован на подмену меток (Label-Flip); не выявляет скрытые backdoor-триггеры и clean-label атаки. Кандидат требует выборочной проверки.",
        },
        {
            "id": "ood",
            "name": "Вне тематики (Deep k-NN OOD)",
            "version": "0.1",
            "state": "available",
            "description": f"Двойное косинусное расстояние k-NN (глобальное по всем классам и внутри своего класса) по L2-эмбеддингам ResNet18 для выявления чужеродных изображений. {extractor_note}.",
            "limitations": "Для классов с менее чем 3 снимками внутриклассовая оценка пропускается; редкие ракурсы требуют проверки аудитором.",
        },
        {
            "id": "visual_anomaly",
            "name": "Визуальные аномалии (Isolation Forest)",
            "version": "0.2",
            "state": "available",
            "description": f"Внутриклассовый поиск визуальных выбросов алгоритмом Isolation Forest. {extractor_note}.",
            "limitations": "Редкие или нестандартные корректные фотографии тоже могут получать высокий балл аномальности.",
        },
        {
            "id": "duplicates",
            "name": "Полные дубликаты (SHA-256)",
            "version": "0.2",
            "state": "available",
            "description": "Точное побайтовое сравнение файлов по хэш-сумме SHA-256 с выделением кросс-классовых повторов.",
            "limitations": "Находит только точные копии; пережатые или обрезанные дубликаты не совпадают по SHA-256.",
        },
    ]


# Serve built React frontend when running standalone desktop / production build
if DIST_DIR.is_dir():
    assets_dir = DIST_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(404, "Not found")
        candidate = (DIST_DIR / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(DIST_DIR.resolve()):
            return FileResponse(str(candidate))
        index = DIST_DIR / "index.html"
        if index.is_file():
            return FileResponse(str(index))
        raise HTTPException(404, "UI bundle not found")
