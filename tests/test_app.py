import io
import sqlite3
import time
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend import features, main, ood


def make_dataset(root: Path, per_class: int = 8):
    palette = {
        "cats": (190, 120, 90),
        "dogs": (90, 150, 200),
    }
    for cls, color in palette.items():
        folder = root / "train" / cls
        folder.mkdir(parents=True)
        for n in range(per_class):
            image = Image.new("RGB", (64, 64), (235, 235, 235))
            draw = ImageDraw.Draw(image)
            if cls == "cats":
                draw.ellipse((10, 12, 54, 54), fill=(color[0] + n, color[1], color[2]))
            else:
                draw.rectangle((10, 12, 54, 54), fill=(color[0], color[1] + n, color[2]))
            image.save(folder / f"{n}.png")


def _wait_run(client: TestClient, run_id: str) -> dict:
    for _ in range(200):
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] in ("completed", "failed", "cancelled"):
            return run
        time.sleep(0.05)
    raise AssertionError("Run did not finish in time")


def test_core_project_scan_analysis_review_export(tmp_path, monkeypatch):
    data = tmp_path / "dataset"
    make_dataset(data, per_class=8)
    # Cross-class duplicate + corrupt file + unsupported file + empty class
    source = data / "train" / "cats" / "0.png"
    (data / "train" / "dogs" / "dup.png").write_bytes(source.read_bytes())
    (data / "train" / "cats" / "broken.png").write_bytes(b"broken")
    (data / "train" / "cats" / "notes.txt").write_text("ignored", encoding="utf-8")
    (data / "train" / "empty_cls").mkdir(parents=True)

    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "db")
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "db" / "test.sqlite3")

    with TestClient(main.app) as client:
        project = client.post("/api/projects", json={"name": "QA", "dataset_path": str(data)}).json()
        pid = project["id"]

        scan = client.post(f"/api/projects/{pid}/scan")
        assert scan.status_code == 200
        sdata = scan.json()
        assert sdata["total"] == 18 and sdata["corrupt"] == 1 and sdata["duplicates"] == 1
        assert sdata["skipped"] == 1 and sdata["empty_classes"] == 1

        started = client.post(
            f"/api/projects/{pid}/analyze",
            json={"detectors": ["label_quality", "visual_anomaly", "duplicates"], "contamination": 0.15, "cv_folds": 4},
        )
        assert started.status_code == 200
        run = _wait_run(client, started.json()["id"])
        assert run["status"] == "completed", run
        assert run["configuration"]["cv_folds_used"] == 4

        found = client.get(f"/api/projects/{pid}/images").json()
        assert len(found) == 18

        # Paged endpoint & control sample endpoint
        paged = client.get(f"/api/projects/{pid}/images/paged?limit=5&offset=0").json()
        assert paged["total"] == 18 and len(paged["items"]) == 5

        ctrl = client.get(f"/api/projects/{pid}/control-sample?size=5&seed=42").json()
        assert "items" in ctrl and ctrl["total_unflagged"] >= 1

        # Verify latest-review export rule:
        # target_keep: confirmed -> then rejected (MUST remain in export.zip!)
        # target_drop: confirmed (MUST be excluded from export.zip!)
        flagged = [x for x in found if x["risk"] is not None]
        assert len(flagged) >= 2
        target_keep, target_drop = flagged[0], flagged[1]

        assert client.post(f"/api/images/{target_keep['id']}/review", json={"status": "confirmed"}).status_code == 200
        assert (
            client.post(
                f"/api/images/{target_keep['id']}/review",
                json={"status": "rejected", "reason": "Редкий, но допустимый пример"},
            ).status_code
            == 200
        )
        assert client.post(f"/api/images/{target_drop['id']}/review", json={"status": "confirmed"}).status_code == 200

        current = next(x for x in client.get(f"/api/projects/{pid}/images").json() if x["id"] == target_keep["id"])
        assert current["review_status"] == "rejected"
        assert current["review_reason"] == "Редкий, но допустимый пример"

        assert client.get(f"/api/projects/{pid}/report.csv").status_code == 200
        assert client.get(f"/api/projects/{pid}/report.pdf").status_code == 200

        archive = client.get(f"/api/projects/{pid}/export.zip")
        assert archive.status_code == 200 and archive.content[:2] == b"PK"
        with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
            names = set(zf.namelist())
            assert target_keep["file_path"] in names, "Rejected-after-confirmed file must NOT be excluded!"
            assert target_drop["file_path"] not in names, "Confirmed file MUST be excluded!"
            assert "setlens_export.json" in names


def test_csv_manifest_path_traversal_rejected(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    outside = tmp_path / "outside.jpg"
    Image.new("RGB", (5, 5)).save(outside)
    (root / "labels.csv").write_text("image_path,label\n../outside.jpg,cat\n", encoding="utf-8")
    try:
        main.discover_images(root)
    except Exception as exc:
        assert "за пределами датасета" in str(exc.detail)
    else:
        raise AssertionError("manifest path traversal should be rejected")


def test_csv_manifest_export_cleans_labels_csv(tmp_path, monkeypatch):
    root = tmp_path / "csv_ds"
    img_dir = root / "images"
    img_dir.mkdir(parents=True)
    rows_csv = ["image_path,label"]
    for idx in range(4):
        p = img_dir / f"s_{idx}.png"
        Image.new("RGB", (32, 32), (200 if idx < 2 else 30, 80, 120)).save(p)
        rows_csv.append(f"images/s_{idx}.png,{'cats' if idx < 2 else 'dogs'}")
    (root / "labels.csv").write_text("\n".join(rows_csv) + "\n", encoding="utf-8")

    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "db")
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "db" / "test.sqlite3")

    with TestClient(main.app) as client:
        project = client.post("/api/projects", json={"name": "CSV QA", "dataset_path": str(root)}).json()
        pid = project["id"]
        assert client.post(f"/api/projects/{pid}/scan").status_code == 200
        imgs = client.get(f"/api/projects/{pid}/images").json()
        drop = imgs[0]
        keep = imgs[1]
        assert client.post(f"/api/images/{drop['id']}/review", json={"status": "confirmed"}).status_code == 200

        archive = client.get(f"/api/projects/{pid}/export.zip")
        assert archive.status_code == 200
        with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
            names = set(zf.namelist())
            assert drop["file_path"] not in names
            assert keep["file_path"] in names
            cleaned_csv = zf.read("labels.csv").decode("utf-8")
            assert drop["file_path"] not in cleaned_csv
            assert keep["file_path"] in cleaned_csv


def test_mixed_folders_and_nested_csv_manifest(tmp_path):
    root = tmp_path / "composite"
    (root / "folder_ds" / "train" / "cats").mkdir(parents=True)
    Image.new("RGB", (24, 24), (200, 100, 100)).save(root / "folder_ds" / "train" / "cats" / "c1.png")

    csv_sub = root / "csv_ds"
    (csv_sub / "images").mkdir(parents=True)
    Image.new("RGB", (24, 24), (100, 100, 200)).save(csv_sub / "images" / "sample_0001.png")
    (csv_sub / "labels.csv").write_text("image_path,label\nimages/sample_0001.png,dogs\n", encoding="utf-8")

    entries, issues = main.discover_images_detailed(root)
    classes = {cls for _, _, cls in entries}
    assert classes == {"cats", "dogs"}, f"Expected real classes without 'images', got {classes}"
    assert "images" not in classes
    assert not issues


def test_rescan_preserves_auditor_reviews(tmp_path, monkeypatch):
    data = tmp_path / "dataset"
    make_dataset(data, per_class=5)

    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "db")
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "db" / "test.sqlite3")

    with TestClient(main.app) as client:
        project = client.post("/api/projects", json={"name": "Persist QA", "dataset_path": str(data)}).json()
        pid = project["id"]
        assert client.post(f"/api/projects/{pid}/scan").status_code == 200

        imgs = client.get(f"/api/projects/{pid}/images").json()
        reviewed_item = imgs[0]
        assert client.post(
            f"/api/images/{reviewed_item['id']}/review",
            json={"status": "confirmed", "comment": "Проверено вручную"},
        ).status_code == 200

        # Add a new drop-in photo and re-scan (simulating 1-click re-check)
        Image.new("RGB", (64, 64), (10, 220, 40)).save(data / "train" / "cats" / "new_dropin.png")
        rescan = client.post(f"/api/projects/{pid}/scan")
        assert rescan.status_code == 200
        assert rescan.json()["total"] == 11

        after = {x["file_path"]: x for x in client.get(f"/api/projects/{pid}/images").json()}
        assert after[reviewed_item["file_path"]]["id"] == reviewed_item["id"]
        assert after[reviewed_item["file_path"]]["review_status"] == "confirmed"
        assert "train/cats/new_dropin.png" in after


def test_letterbox_preprocessing_preserves_edges_and_pads_imagenet(tmp_path):
    wide_path = tmp_path / "wide.png"
    wide = Image.new("RGB", (320, 64), features.IMAGENET_PAD_RGB)
    draw_w = ImageDraw.Draw(wide)
    draw_w.rectangle((0, 0, 24, 63), fill=(255, 0, 0))
    draw_w.rectangle((295, 0, 319, 63), fill=(0, 0, 255))
    wide.save(wide_path)

    tensor_w = features.preprocess_image_onnx(wide_path)
    assert tensor_w.shape == (3, 224, 224)
    assert tensor_w.dtype == np.float32
    # Top and bottom letterbox bars should normalize near 0.0
    assert float(np.max(np.abs(tensor_w[:, :40, :]))) < 0.03
    assert float(np.max(np.abs(tensor_w[:, -40:, :]))) < 0.03
    # Far-left red and far-right blue markers must survive without center-crop loss
    assert tensor_w[0, 112, 2] > 1.8 and tensor_w[2, 112, 2] < -1.5
    assert tensor_w[2, 112, 221] > 1.8 and tensor_w[0, 112, 221] < -1.5

    tall_path = tmp_path / "tall.png"
    tall = Image.new("RGB", (64, 320), features.IMAGENET_PAD_RGB)
    draw_t = ImageDraw.Draw(tall)
    draw_t.rectangle((0, 0, 63, 24), fill=(0, 255, 0))
    draw_t.rectangle((0, 295, 63, 319), fill=(255, 255, 0))
    tall.save(tall_path)

    tensor_t = features.preprocess_image_onnx(tall_path)
    assert tensor_t.shape == (3, 224, 224)
    assert float(np.max(np.abs(tensor_t[:, :, :40]))) < 0.03
    assert float(np.max(np.abs(tensor_t[:, :, -40:]))) < 0.03
    assert tensor_t[1, 2, 112] > 1.8 and tensor_t[0, 2, 112] < -1.5
    assert tensor_t[0, 221, 112] > 1.8 and tensor_t[1, 221, 112] > 1.8 and tensor_t[2, 221, 112] < -1.5


def test_embedding_cache_key_version_isolation(tmp_path, monkeypatch):
    assert features.MODEL_NAME_ONNX == "resnet18_onnx_224_lb"

    data = tmp_path / "dataset"
    make_dataset(data, per_class=4)
    snapshot_before = {
        p.relative_to(data).as_posix(): (p.stat().st_mtime_ns, p.read_bytes())
        for p in sorted(data.rglob("*"))
        if p.is_file()
    }

    db_dir = tmp_path / "db"
    db_file = db_dir / "test.sqlite3"
    monkeypatch.setattr(main, "DATA_DIR", db_dir)
    monkeypatch.setattr(main, "DB_PATH", db_file)

    sample_file = data / "train" / "cats" / "0.png"
    sample_hash = main.fingerprint(sample_file)
    stale_vec = np.full(512, 999.0, dtype=np.float32)

    with TestClient(main.app) as client:
        # Seed legacy CenterCrop cache entry to verify it is never mixed into Letterbox runs
        main._cache_store([(sample_hash, "resnet18_onnx_224", stale_vec)])

        project = client.post("/api/projects", json={"name": "Cache QA", "dataset_path": str(data)}).json()
        pid = project["id"]
        assert client.post(f"/api/projects/{pid}/scan").status_code == 200

        started = client.post(
            f"/api/projects/{pid}/analyze",
            json={"detectors": ["label_quality"], "contamination": 0.05, "cv_folds": 2},
        )
        assert started.status_code == 200
        run = _wait_run(client, started.json()["id"])
        assert run["status"] == "completed", run

        expected_model = features.MODEL_NAME_ONNX if features.is_onnx_available() else features.MODEL_NAME_FALLBACK
        assert run["configuration"]["extractor"] == expected_model

        with sqlite3.connect(db_file) as cx:
            rows_cached = cx.execute(
                "SELECT model_name, vector FROM embeddings WHERE file_hash=?",
                (sample_hash,),
            ).fetchall()
        by_model = {m: np.frombuffer(v, dtype=np.float32) for m, v in rows_cached}
        assert "resnet18_onnx_224" in by_model
        assert expected_model in by_model
        assert not np.allclose(by_model[expected_model], stale_vec)

    # Dataset folder must remain strictly Read-Only
    snapshot_after = {
        p.relative_to(data).as_posix(): (p.stat().st_mtime_ns, p.read_bytes())
        for p in sorted(data.rglob("*"))
        if p.is_file()
    }
    assert snapshot_after == snapshot_before


def test_ood_small_class_guard_and_mad_robustness():
    rng = np.random.default_rng(7)
    # Two tight clusters of 8 items + 1 tiny class (<3) + 1 far outlier in class A
    base_a = np.zeros(16, dtype=np.float32)
    base_a[0] = 1.0
    base_b = np.zeros(16, dtype=np.float32)
    base_b[1] = 1.0
    alien_vec = np.zeros(16, dtype=np.float32)
    alien_vec[2] = 1.0

    vecs = []
    recs = []
    idx = 0
    for i in range(8):
        v = base_a + rng.normal(0, 0.015, size=16).astype(np.float32)
        vecs.append(v)
        recs.append({"id": idx + 1, "class_name": "alpha"})
        idx += 1
    vecs.append(alien_vec)
    recs.append({"id": idx + 1, "class_name": "alpha"})
    alien_id = idx + 1
    idx += 1

    for i in range(8):
        v = base_b + rng.normal(0, 0.015, size=16).astype(np.float32)
        vecs.append(v)
        recs.append({"id": idx + 1, "class_name": "beta"})
        idx += 1

    # Class with < 3 samples must be safely skipped
    for i in range(2):
        v = np.zeros(16, dtype=np.float32)
        v[3 + i] = 1.0
        vecs.append(v)
        recs.append({"id": idx + 1, "class_name": "tiny"})
        idx += 1

    X = np.vstack(vecs)
    id_to_idx = {r["id"]: i for i, r in enumerate(recs)}
    found = ood.detect_ood(recs, id_to_idx, X, "test_extractor")

    flagged_ids = [d[0] for d in found]
    assert flagged_ids == [alien_id]
    _, det_name, score, _, meta = found[0]
    assert det_name == "ood"
    assert 0.78 <= score <= 0.92
    assert meta["z_global"] >= 1.9 and meta["z_class"] >= 2.2


def test_ood_detector_flags_alien_image_and_exposes_contract(tmp_path, monkeypatch):
    data = tmp_path / "dataset"
    make_dataset(data, per_class=10)

    # Create a sharply alien high-contrast checkerboard texture inside cats
    alien = Image.new("RGB", (64, 64), (0, 0, 0))
    draw = ImageDraw.Draw(alien)
    for y in range(0, 64, 4):
        for x in range(0, 64, 4):
            if (x // 4 + y // 4) % 2 == 0:
                draw.rectangle((x, y, x + 3, y + 3), fill=(0, 255, 180))
            else:
                draw.rectangle((x, y, x + 3, y + 3), fill=(255, 0, 220))
    alien.save(data / "train" / "cats" / "alien_ood.png")

    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "db")
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "db" / "test.sqlite3")

    with TestClient(main.app) as client:
        project = client.post("/api/projects", json={"name": "OOD QA", "dataset_path": str(data)}).json()
        pid = project["id"]
        assert client.post(f"/api/projects/{pid}/scan").status_code == 200

        mods = client.get(f"/api/projects/{pid}/modules").json()
        assert any(m["id"] == "ood" for m in mods)

        started = client.post(
            f"/api/projects/{pid}/analyze",
            json={"detectors": ["label_quality", "ood", "visual_anomaly", "duplicates"], "contamination": 0.05, "cv_folds": 4},
        )
        assert started.status_code == 200
        run = _wait_run(client, started.json()["id"])
        assert run["status"] == "completed", run

        items = client.get(f"/api/projects/{pid}/images").json()
        alien_item = next(x for x in items if x["file_name"] == "alien_ood.png")
        assert alien_item["is_ood"] is True
        assert 0.78 <= alien_item["ood_score"] <= 0.92
        assert alien_item["risk"] >= alien_item["ood_score"] >= 0.78
        assert alien_item["ood_z_global"] >= 1.9
        assert alien_item["ood_z_class"] >= 2.2
        assert "ood" in (alien_item["detectors"] or "").split(",")

        ood_detail = next(d for d in alien_item["detections_detail"] if d["detector_name"] == "ood")
        assert ood_detail["metadata"]["method"] == "Deep k-NN OOD"

        # Regular in-distribution samples should not receive false OOD flags
        clean_ood = [x for x in items if x["file_name"] != "alien_ood.png" and x["is_ood"]]
        assert not clean_ood

        # Detector filter query must return the OOD image
        filtered = client.get(f"/api/projects/{pid}/images?detector=ood").json()
        assert [x["file_name"] for x in filtered] == ["alien_ood.png"]

        csv_resp = client.get(f"/api/projects/{pid}/report.csv")
        assert csv_resp.status_code == 200 and "is_ood" in csv_resp.text
        assert client.get(f"/api/projects/{pid}/report.pdf").status_code == 200
