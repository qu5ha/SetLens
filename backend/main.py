from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import sqlite3
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from PIL import Image, ImageOps
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / ".setlens"
DB_PATH = DATA_DIR / "setlens.sqlite3"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
@asynccontextmanager
async def lifespan(_app):
    init_db()
    yield

app = FastAPI(title="SetLens API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])
run_jobs: dict[str, dict[str, Any]] = {}
job_lock = threading.Lock()

def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def db() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cx = sqlite3.connect(DB_PATH, timeout=30)
    cx.row_factory = sqlite3.Row
    cx.execute("PRAGMA foreign_keys=ON")
    return cx

def init_db() -> None:
    with db() as cx:
        cx.executescript("""
        CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY,name TEXT NOT NULL,dataset_path TEXT,created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS images(id INTEGER PRIMARY KEY,project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,file_path TEXT NOT NULL,file_name TEXT NOT NULL,class_name TEXT NOT NULL,file_hash TEXT,size INTEGER,width INTEGER,height INTEGER,validation_status TEXT NOT NULL,UNIQUE(project_id,file_path));
        CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,started_at TEXT NOT NULL,finished_at TEXT,status TEXT NOT NULL,configuration TEXT NOT NULL,processed_count INTEGER DEFAULT 0,findings_count INTEGER DEFAULT 0,duration REAL DEFAULT 0,error TEXT);
        CREATE TABLE IF NOT EXISTS detections(id INTEGER PRIMARY KEY,image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,detector_name TEXT NOT NULL,score REAL NOT NULL,reason TEXT NOT NULL,metadata TEXT NOT NULL DEFAULT '{}');
        CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY,image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,detection_id INTEGER REFERENCES detections(id) ON DELETE SET NULL,status TEXT NOT NULL,reason TEXT,comment TEXT,reviewed_at TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS idx_images_project ON images(project_id); CREATE INDEX IF NOT EXISTS idx_det_run ON detections(run_id); CREATE INDEX IF NOT EXISTS idx_reviews_image ON reviews(image_id);
        """)
        if not cx.execute("SELECT 1 FROM projects LIMIT 1").fetchone():
            demo=ROOT/'demo_dataset'
            if demo.exists():cx.execute("INSERT INTO projects VALUES(?,?,?,?,?)",(str(uuid.uuid4()),'Демонстрационный набор',str(demo.resolve()),now(),now()))

def rows(query: str, args: tuple = ()) -> list[dict]:
    with db() as cx: return [dict(r) for r in cx.execute(query, args).fetchall()]

class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    dataset_path: str | None = None

class ReviewIn(BaseModel):
    status: str
    reason: str | None = None
    comment: str | None = None

class AnalysisIn(BaseModel):
    detectors: list[str] = ["label_quality", "visual_anomaly", "duplicates", "spectral"]
    contamination: float = Field(default=0.05, ge=0.001, le=0.5)

@app.get("/api/health")
def health(): return {"status": "ok", "app": "SetLens", "version": "0.1.0", "data_dir": str(DATA_DIR)}

@app.get("/api/projects")
def list_projects():
    return rows("""SELECT p.*,
      (SELECT COUNT(*) FROM images i WHERE i.project_id=p.id) image_count,
      (SELECT COUNT(*) FROM runs r WHERE r.project_id=p.id) run_count,
      (SELECT COUNT(*) FROM images i WHERE i.project_id=p.id AND COALESCE((SELECT rv.status FROM reviews rv WHERE rv.image_id=i.id ORDER BY rv.reviewed_at DESC,rv.id DESC LIMIT 1),'pending')='pending') pending_reviews
      FROM projects p ORDER BY p.updated_at DESC""")

@app.post("/api/projects")
def create_project(data: ProjectIn):
    pid = str(uuid.uuid4())
    with db() as cx: cx.execute("INSERT INTO projects VALUES(?,?,?,?,?)", (pid, data.name.strip(), data.dataset_path, now(), now()))
    return rows("SELECT * FROM projects WHERE id=?", (pid,))[0]

@app.patch("/api/projects/{pid}")
def update_project(pid: str, data: ProjectIn):
    with db() as cx:
        cur=cx.execute("UPDATE projects SET name=?,dataset_path=?,updated_at=? WHERE id=?",(data.name.strip(),data.dataset_path,now(),pid))
        if not cur.rowcount: raise HTTPException(404,"Проект не найден")
    return rows("SELECT * FROM projects WHERE id=?",(pid,))[0]

@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    with db() as cx:
        cur=cx.execute("DELETE FROM projects WHERE id=?",(pid,))
        if not cur.rowcount: raise HTTPException(404,"Проект не найден")
    return {"deleted": True}

def get_project(pid: str) -> dict:
    p=rows("SELECT * FROM projects WHERE id=?",(pid,))
    if not p: raise HTTPException(404,"Проект не найден")
    return p[0]

def discover_images(dataset: Path):
    if not dataset.exists() or not dataset.is_dir(): raise HTTPException(400,"Укажите существующую папку датасета")
    manifest=dataset/'labels.csv'
    if manifest.is_file():
        with manifest.open('r',encoding='utf-8-sig',newline='') as stream:
            sample=stream.read(4096);stream.seek(0)
            try: dialect=csv.Sniffer().sniff(sample,delimiters=',;\t')
            except csv.Error: dialect=csv.excel
            reader=csv.DictReader(stream,dialect=dialect)
            fields={str(name).strip().lower():name for name in (reader.fieldnames or [])}
            path_key=next((fields[k] for k in ('image_path','filepath','path','file_path') if k in fields),None)
            label_key=next((fields[k] for k in ('label','class','class_name','category') if k in fields),None)
            if not path_key or not label_key:raise HTTPException(400,"В labels.csv ожидаются столбцы image_path и label")
            entries=[]
            for line,row in enumerate(reader,start=2):
                rel=str(row.get(path_key,'')).strip();cls=str(row.get(label_key,'')).strip()
                if not rel or not cls:continue
                candidate=(dataset/rel).resolve()
                if not candidate.is_relative_to(dataset.resolve()):raise HTTPException(400,f"Путь за пределами датасета в labels.csv, строка {line}")
                if not candidate.is_file():
                    # Keep missing entries in the validation report under their expected relative path.
                    entries.append((candidate,Path(rel).as_posix(),cls));continue
                if candidate.suffix.lower() in IMAGE_EXTS:entries.append((candidate,candidate.relative_to(dataset).as_posix(),cls))
            return entries
    entries=[]
    for f in dataset.rglob("*"):
        if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS: continue
        rel=f.relative_to(dataset).as_posix()
        parts=Path(rel).parts
        # ImageFolder train/class/image and class/image; CSV is optional in later setup.
        cls=parts[-2] if len(parts)>1 else "Без класса"
        if cls.lower() in {"train","test","val","valid","validation"} and len(parts)>2: cls=parts[-2]
        entries.append((f,rel,cls))
    return entries

def fingerprint(path: Path):
    h=hashlib.sha256();
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def image_features(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert("RGB")
        hist=np.concatenate([np.histogram(np.asarray(im)[:,:,c],bins=16,range=(0,256),density=True)[0] for c in range(3)])
        tiny=np.asarray(im.resize((12,12),Image.Resampling.BILINEAR),dtype=np.float32).reshape(-1)/255.0
        gray=np.asarray(im.convert("L").resize((8,8)),dtype=np.float32)
        return np.concatenate([hist,tiny,gray.reshape(-1)/255.0]).astype(np.float32)

@app.post("/api/projects/{pid}/scan")
def scan_dataset(pid: str):
    project=get_project(pid)
    if not project.get("dataset_path"): raise HTTPException(400,"Сначала укажите путь к датасету")
    dataset=Path(project["dataset_path"]).expanduser().resolve()
    items=discover_images(dataset)
    if not items: raise HTTPException(400,"В указанной папке не найдены изображения поддерживаемых форматов")
    seen={}; records=[]
    with db() as cx:
        cx.execute("DELETE FROM images WHERE project_id=?",(pid,))
        for f,rel,cls in items:
            status="valid";size=f.stat().st_size if f.exists() else 0;width=height=None;digest=None
            try:
                digest=fingerprint(f)
                with Image.open(f) as im: im.verify()
                with Image.open(f) as im: width,height=im.size
                if digest in seen: status="duplicate"
                else: seen[digest]=rel
            except Exception as ex: status="corrupt";digest=digest or hashlib.sha256(rel.encode()).hexdigest()
            cx.execute("INSERT INTO images(project_id,file_path,file_name,class_name,file_hash,size,width,height,validation_status) VALUES(?,?,?,?,?,?,?,?,?)",(pid,rel,f.name,cls,digest,size,width,height,status))
            records.append({"path":rel,"class":cls,"status":status})
        cx.execute("UPDATE projects SET updated_at=? WHERE id=?",(now(),pid))
    return {"project_id":pid,"dataset_path":str(dataset),"total":len(items),"valid":sum(r['status']=='valid' for r in records),"duplicates":sum(r['status']=='duplicate' for r in records),"corrupt":sum(r['status']=='corrupt' for r in records),"classes":len({r['class'] for r in records}),"class_counts":{c:sum(r['class']==c for r in records) for c in sorted({r['class'] for r in records})},"records":records[:500]}

@app.get("/api/projects/{pid}/summary")
def summary(pid: str):
    p=get_project(pid)
    with db() as cx:
        image=cx.execute("SELECT COUNT(*) total,COUNT(DISTINCT class_name) classes,SUM(validation_status='corrupt') corrupt,SUM(validation_status='duplicate') duplicates FROM images WHERE project_id=?",(pid,)).fetchone()
        findings=cx.execute("SELECT COUNT(DISTINCT d.image_id) n FROM detections d WHERE d.run_id=(SELECT id FROM runs WHERE project_id=? AND status='completed' ORDER BY started_at DESC LIMIT 1)",(pid,)).fetchone()[0]
        reviews=cx.execute("SELECT COUNT(*) total,SUM(status='confirmed') confirmed,SUM(status='rejected') rejected,SUM(status='pending') pending FROM images i JOIN reviews rv ON rv.id=(SELECT rvi.id FROM reviews rvi WHERE rvi.image_id=i.id ORDER BY rvi.reviewed_at DESC,rvi.id DESC LIMIT 1) WHERE i.project_id=?",(pid,)).fetchone()
        last=cx.execute("SELECT * FROM runs WHERE project_id=? ORDER BY started_at DESC LIMIT 1",(pid,)).fetchone()
    return {"project":p,"images":dict(image),"findings":findings,"reviews":dict(reviews),"last_run":dict(last) if last else None}

def analyze_job(pid: str, run_id: str, config: dict):
    start=time.monotonic()
    try:
        p=get_project(pid);base=Path(p['dataset_path']).expanduser().resolve()
        images=rows("SELECT * FROM images WHERE project_id=?",(pid,))
        valid=[r for r in images if r['validation_status']=='valid']
        if not valid: raise ValueError("Нет целых изображений для анализа. Выполните проверку датасета.")
        feats=[];feat_ids=[]
        for idx,r in enumerate(valid):
            try: feats.append(image_features((base/r['file_path']).resolve()));feat_ids.append(r['id'])
            except Exception: continue
            with job_lock:
                if run_id in run_jobs:run_jobs[run_id].update(progress=5+int(45*(idx+1)/len(valid)),processed=idx+1)
        X=np.vstack(feats) if feats else np.empty((0,1));id_to_idx={iid:i for i,iid in enumerate(feat_ids)}
        detections=[];detectors=config['detectors'];n=len(feat_ids)
        # Per-class local outlier score on deterministic image descriptors.
        if 'visual_anomaly' in detectors and n>=4:
            for cls in sorted({r['class_name'] for r in valid}):
                subset=[r for r in valid if r['class_name']==cls and r['id'] in id_to_idx]
                if len(subset)<4: continue
                ix=[id_to_idx[r['id']] for r in subset];mat=X[ix];cont=min(config['contamination'],max(1/len(subset),0.01))
                model=IsolationForest(n_estimators=100,contamination=cont,random_state=17,n_jobs=1).fit(mat);scores=-model.score_samples(mat);lo=float(scores.min());hi=float(scores.max());scores=(scores-lo)/(hi-lo+1e-9)
                for r,s in zip(subset,scores):
                    if s>=0.65:detections.append((r['id'],'visual_anomaly',float(s),'Изображение заметно отличается от других файлов этого класса',{}))
        with job_lock:
            if run_id in run_jobs:run_jobs[run_id]['progress']=65
        # Nearest-neighbour label consistency: flag only confident disagreement.
        if 'label_quality' in detectors and n>=5:
            norms=np.linalg.norm(X,axis=1,keepdims=True);Z=X/(norms+1e-8)
            for i,r in enumerate([x for x in valid if x['id'] in id_to_idx]):
                idx=id_to_idx[r['id']];sim=Z@Z[idx];sim[idx]=-1
                near=np.argsort(sim)[-min(7,n-1):];same=sum(valid_id in {x['id'] for x in valid if x['class_name']==r['class_name']} for valid_id in [feat_ids[j] for j in near])/len(near)
                if same<=0.25 and sim[near].max()>0.75:
                    detections.append((r['id'],'label_quality',float(1-same),'Похожие изображения соседей имеют другую метку класса',{"neighbor_agreement":round(float(same),3)}))
        with job_lock:
            if run_id in run_jobs:run_jobs[run_id]['progress']=78
        # Exact duplicate detection is based on SHA-256 collected at scan time.
        if 'duplicates' in detectors:
            groups={}
            for r in images:
                if r['file_hash']:groups.setdefault(r['file_hash'],[]).append(r)
            for grp in groups.values():
                if len(grp)>1:
                    for r in grp[1:]:detections.append((r['id'],'duplicates',1.0,'Полное совпадение содержимого файла (SHA-256)',{"duplicate_of":grp[0]['file_path']}))
        with job_lock:
            if run_id in run_jobs:run_jobs[run_id]['progress']=86
        # Spectral-signature screening using the top principal component per class.
        if 'spectral' in detectors and n>=8:
            for cls in sorted({r['class_name'] for r in valid}):
                subset=[r for r in valid if r['class_name']==cls and r['id'] in id_to_idx]
                if len(subset)<8:continue
                ix=[id_to_idx[r['id']] for r in subset];mat=X[ix];center=mat-mat.mean(axis=0);k=max(1,min(8,len(subset)//4));pca=PCA(n_components=min(k,mat.shape[1],len(subset)-1),random_state=17).fit(center);projection=center@pca.components_[0];score=(projection-projection.mean())**2;threshold=np.quantile(score,1-config['contamination'])
                for r,s in zip(subset,score):
                    if s>=threshold:detections.append((r['id'],'spectral',float(min(1,s/(threshold+1e-9)*0.75)),'Аномальный вклад в главную спектральную компоненту класса; требуется ручная проверка',{"method":"class-wise PCA screening"}))
        with job_lock:
            if run_id in run_jobs:run_jobs[run_id]['progress']=95
        with db() as cx:
            for image_id,detector,score,reason,metadata in detections:
                cx.execute("INSERT INTO detections(image_id,run_id,detector_name,score,reason,metadata) VALUES(?,?,?,?,?,?)",(image_id,run_id,detector,max(0,min(1,score)),reason,json.dumps(metadata,ensure_ascii=False)))
        duration=time.monotonic()-start
        with db() as cx:
            cx.execute("UPDATE runs SET status='completed',finished_at=?,processed_count=?,findings_count=?,duration=? WHERE id=?",(now(),len(images),len({d[0] for d in detections}),duration,run_id))
            for image_id,_,_,_,_ in detections:
                if not cx.execute("SELECT 1 FROM reviews WHERE image_id=? AND status='pending'",(image_id,)).fetchone():cx.execute("INSERT INTO reviews(image_id,status,reviewed_at) VALUES(?,'pending',?)",(image_id,now()))
        with job_lock:run_jobs[run_id].update(status='completed',progress=100,processed=len(images),findings=len({d[0] for d in detections}),duration=duration)
    except Exception as exc:
        with db() as cx:cx.execute("UPDATE runs SET status='failed',finished_at=?,error=? WHERE id=?",(now(),str(exc),run_id))
        with job_lock:run_jobs[run_id].update(status='failed',error=str(exc))

@app.post("/api/projects/{pid}/analyze")
def start_analysis(pid: str, data: AnalysisIn):
    get_project(pid)
    allowed={'label_quality','visual_anomaly','duplicates','spectral'}
    if not data.detectors or any(x not in allowed for x in data.detectors):raise HTTPException(400,"Выбран неизвестный метод анализа")
    rid=str(uuid.uuid4());config=data.model_dump();
    with db() as cx:cx.execute("INSERT INTO runs(id,project_id,started_at,status,configuration) VALUES(?,?,?,'queued',?)",(rid,pid,now(),json.dumps(config)))
    image_count=rows("SELECT COUNT(*) n FROM images WHERE project_id=?",(pid,))[0]['n']
    with job_lock:run_jobs[rid]={"id":rid,"status":"queued","progress":0,"processed":0,"processed_count":image_count,"findings":0}
    def worker():
        with db() as cx:cx.execute("UPDATE runs SET status='running' WHERE id=?",(rid,))
        with job_lock:run_jobs[rid]['status']='running'
        analyze_job(pid,rid,config)
    threading.Thread(target=worker,daemon=True).start()
    return {"id":rid,"status":"queued"}

@app.get("/api/runs/{rid}")
def get_run(rid: str):
    result=rows("SELECT * FROM runs WHERE id=?",(rid,))
    if not result:raise HTTPException(404,"Запуск не найден")
    with job_lock:runtime=run_jobs.get(rid,{})
    return {**result[0],**runtime,"configuration":json.loads(result[0]['configuration'])}

@app.get("/api/projects/{pid}/runs")
def project_runs(pid: str):get_project(pid);return rows("SELECT * FROM runs WHERE project_id=? ORDER BY started_at DESC",(pid,))

@app.get("/api/projects/{pid}/images")
def get_images(pid: str, q: str="", detector: str="", status: str="", limit: int=500, offset: int=0):
    get_project(pid);params=[pid];where="i.project_id=?"
    if q:where+=" AND (i.file_name LIKE ? OR i.class_name LIKE ? OR i.file_path LIKE ?)";params += [f"%{q}%"]*3
    if detector:where+=" AND d.detector_name=?";params.append(detector)
    if status:where+=" AND (rv.status=? OR i.validation_status=?)";params.extend([status,status])
    params.extend([min(max(limit,1),1000),max(offset,0)])
    return rows(f"""SELECT i.*,
      SUM(CASE d.detector_name WHEN 'label_quality' THEN d.score*0.35 WHEN 'visual_anomaly' THEN d.score*0.30 WHEN 'spectral' THEN d.score*0.20 WHEN 'duplicates' THEN d.score*0.15 ELSE 0 END)
        / NULLIF(SUM(CASE d.detector_name WHEN 'label_quality' THEN 0.35 WHEN 'visual_anomaly' THEN 0.30 WHEN 'spectral' THEN 0.20 WHEN 'duplicates' THEN 0.15 ELSE 0 END),0) risk,
      GROUP_CONCAT(DISTINCT d.detector_name) detectors,GROUP_CONCAT(DISTINCT d.reason) reasons,rv.status review_status,rv.reason review_reason,rv.comment review_comment,rv.reviewed_at
      FROM images i LEFT JOIN detections d ON d.image_id=i.id AND d.run_id=(SELECT r.id FROM runs r WHERE r.project_id=i.project_id AND r.status='completed' ORDER BY r.started_at DESC LIMIT 1) LEFT JOIN reviews rv ON rv.id=(SELECT rvi.id FROM reviews rvi WHERE rvi.image_id=i.id ORDER BY rvi.reviewed_at DESC,rvi.id DESC LIMIT 1) WHERE {where} GROUP BY i.id ORDER BY COALESCE(risk,0) DESC,i.file_name LIMIT ? OFFSET ?""",tuple(params))

@app.get("/api/images/{image_id}/preview")
def preview(image_id: int):
    found=rows("SELECT i.file_path,p.dataset_path FROM images i JOIN projects p ON p.id=i.project_id WHERE i.id=?",(image_id,))
    if not found:raise HTTPException(404,"Изображение не найдено")
    file=(Path(found[0]['dataset_path']).resolve()/found[0]['file_path']).resolve()
    if not file.is_relative_to(Path(found[0]['dataset_path']).resolve()) or not file.exists():raise HTTPException(404,"Файл недоступен")
    try:
        im=Image.open(file).convert('RGB');im.thumbnail((1000,800));buf=io.BytesIO();im.save(buf,format='JPEG',quality=85);buf.seek(0)
        return StreamingResponse(buf,media_type='image/jpeg')
    except Exception:raise HTTPException(422,"Не удалось открыть изображение")

@app.get("/api/images/{image_id}/detections")
def image_detections(image_id: int):
    return rows("SELECT d.*,r.started_at FROM detections d JOIN runs r ON r.id=d.run_id WHERE d.image_id=? ORDER BY d.score DESC",(image_id,))

@app.post("/api/images/{image_id}/review")
def review_image(image_id: int,data:ReviewIn):
    allowed={'confirmed','rejected','changed_reason','deferred'}
    if data.status not in allowed:raise HTTPException(400,"Некорректный статус проверки")
    with db() as cx:
        if not cx.execute("SELECT 1 FROM images WHERE id=?",(image_id,)).fetchone():raise HTTPException(404,"Изображение не найдено")
        latest=cx.execute("SELECT id FROM detections WHERE image_id=? ORDER BY rowid DESC LIMIT 1",(image_id,)).fetchone()
        cx.execute("INSERT INTO reviews(image_id,detection_id,status,reason,comment,reviewed_at) VALUES(?,?,?,?,?,?)",(image_id,latest['id'] if latest else None,data.status,data.reason,data.comment,now()))
    return {"saved":True,"image_id":image_id,"status":data.status}

@app.get("/api/projects/{pid}/report.csv")
def report_csv(pid: str):
    get_project(pid);data=get_images(pid,limit=1000);buf=io.StringIO();fields=['file_path','class_name','validation_status','risk','detectors','reasons','review_status','review_reason','review_comment'];writer=csv.DictWriter(buf,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(data);raw=('\ufeff'+buf.getvalue()).encode('utf-8');return StreamingResponse(io.BytesIO(raw),media_type='text/csv; charset=utf-8',headers={'Content-Disposition':f'attachment; filename="setlens-{pid[:8]}.csv"'})

@app.get("/api/projects/{pid}/report.pdf")
def report_pdf(pid: str):
    stats=summary(pid);buf=io.BytesIO();c=canvas.Canvas(buf,pagesize=A4);w,h=A4;y=h-54
    font_path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/'arial.ttf'
    bold_path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/'arialbd.ttf'
    if font_path.exists():
        if 'SetLensArial' not in pdfmetrics.getRegisteredFontNames():pdfmetrics.registerFont(TTFont('SetLensArial',str(font_path)))
        if bold_path.exists() and 'SetLensArialBold' not in pdfmetrics.getRegisteredFontNames():pdfmetrics.registerFont(TTFont('SetLensArialBold',str(bold_path)))
        regular='SetLensArial';bold='SetLensArialBold' if bold_path.exists() else regular
    else:regular=bold='Helvetica'
    c.setFont(bold,18);c.drawString(48,y,'SetLens | Отчёт анализа');y-=32;c.setFont(regular,10)
    for line in [f"Проект: {stats['project']['name']}",f"Путь: {stats['project'].get('dataset_path') or 'не задан'}",f"Изображений: {stats['images']['total'] or 0}",f"Классов: {stats['images']['classes'] or 0}",f"Повреждённых: {stats['images']['corrupt'] or 0}",f"Дубликатов: {stats['images']['duplicates'] or 0}",f"Подозрительных объектов: {stats['findings']}",f"Проверено: {stats['reviews']['confirmed'] or 0} подтверждено / {stats['reviews']['rejected'] or 0} отклонено"]:
        c.drawString(48,y,line[:110]);y-=18
    c.setFont(regular,9);c.drawString(48,y-8,'Автоматические оценки указывают на признаки для ручной проверки и не доказывают отравление.')
    c.save();buf.seek(0);return StreamingResponse(buf,media_type='application/pdf',headers={'Content-Disposition':f'attachment; filename="setlens-{pid[:8]}.pdf"'})

@app.get("/api/projects/{pid}/export.zip")
def export_dataset(pid: str, exclude: str="confirmed"):
    project=get_project(pid);root=Path(project['dataset_path']).resolve()
    if not root.is_dir():raise HTTPException(400,"Путь к датасету недоступен")
    if exclude not in {'confirmed','confirmed_and_changed'}:raise HTTPException(400,"Некорректное правило экспорта")
    states=['confirmed'] if exclude=='confirmed' else ['confirmed','changed_reason']
    with db() as cx: excluded={r[0] for r in cx.execute(f"SELECT DISTINCT i.file_path FROM images i JOIN reviews rv ON rv.image_id=i.id WHERE i.project_id=? AND rv.status IN ({','.join('?' for _ in states)})",(pid,*states))}
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
        for f in root.rglob('*'):
            if f.is_file() and f.relative_to(root).as_posix() not in excluded and not f.is_symlink():z.write(f,f.relative_to(root).as_posix())
        z.writestr('setlens_export.json',json.dumps({'project':project['name'],'excluded_review_statuses':states,'excluded_files':sorted(excluded),'created_at':now()},ensure_ascii=False,indent=2))
    stream.seek(0);return StreamingResponse(stream,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="setlens-clean-{pid[:8]}.zip"'})

@app.get("/api/projects/{pid}/modules")
def modules(pid: str):
    get_project(pid)
    return [
      {"id":"label_quality","name":"Согласованность меток","version":"0.1","state":"available","description":"Поиск примеров, чьи визуально похожие соседи относятся к другим классам.","limitations":"Эвристика на признаках изображений; кандидат требует проверки."},
      {"id":"visual_anomaly","name":"Визуальные аномалии","version":"0.1","state":"available","description":"Isolation Forest на цветовых и уменьшенных пиксельных признаках внутри класса.","limitations":"Редкие корректные изображения тоже могут быть нетипичными."},
      {"id":"duplicates","name":"Полные дубликаты","version":"0.1","state":"available","description":"Точное сравнение SHA-256 содержимого файлов."},
      {"id":"spectral","name":"Спектральный скрининг","version":"0.1","state":"experimental","description":"Поиск крайних проекций на главную компоненту внутри класса.","limitations":"Исследовательский сигнал, не доказательство backdoor."},
    ]
