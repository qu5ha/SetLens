import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend import main


def make_dataset(root: Path):
    for cls, color in [('cats',(180,130,100)),('dogs',(110,150,190))]:
        folder=root/'train'/cls
        folder.mkdir(parents=True)
        for n in range(5):
            image=Image.new('RGB',(48,48),(235,235,235))
            ImageDraw.Draw(image).ellipse((8+n,8,38,38),fill=(color[0]+n*2,color[1],color[2]))
            image.save(folder/f'{n}.png')


def test_core_project_scan_analysis_review_export(tmp_path,monkeypatch):
    data=tmp_path/'dataset';make_dataset(data)
    source=data/'train'/'cats'/'0.png';(data/'train'/'dogs'/'dup.png').write_bytes(source.read_bytes())
    (data/'train'/'cats'/'broken.png').write_bytes(b'broken')
    monkeypatch.setattr(main,'DATA_DIR',tmp_path/'db')
    monkeypatch.setattr(main,'DB_PATH',tmp_path/'db'/'test.sqlite3')
    with TestClient(main.app) as client:
        project=client.post('/api/projects',json={'name':'QA','dataset_path':str(data)}).json();pid=project['id']
        scan=client.post(f'/api/projects/{pid}/scan')
        assert scan.status_code==200
        assert scan.json()['total']==12 and scan.json()['corrupt']==1 and scan.json()['duplicates']==1
        started=client.post(f'/api/projects/{pid}/analyze',json={'detectors':['duplicates','visual_anomaly'],'contamination':0.1})
        assert started.status_code==200
        run_id=started.json()['id']
        for _ in range(100):
            run=client.get(f'/api/runs/{run_id}').json()
            if run['status'] in ('completed','failed'):break
            time.sleep(0.05)
        assert run['status']=='completed',run
        found=client.get(f'/api/projects/{pid}/images').json()
        assert len(found)==12
        target=next(x for x in found if x['risk'] is not None)
        assert client.post(f"/api/images/{target['id']}/review",json={'status':'confirmed'}).status_code==200
        assert client.get(f'/api/projects/{pid}/report.csv').status_code==200
        rejected=client.post(f"/api/images/{target['id']}/review",json={'status':'rejected','reason':'Редкий, но допустимый пример'})
        assert rejected.status_code==200
        current=next(x for x in client.get(f'/api/projects/{pid}/images').json() if x['id']==target['id'])
        assert current['review_status']=='rejected' and current['review_reason']=='Редкий, но допустимый пример'
        assert client.get(f'/api/projects/{pid}/summary').json()['reviews']['rejected']==1
        assert client.get(f'/api/projects/{pid}/report.pdf').status_code==200
        archive=client.get(f'/api/projects/{pid}/export.zip')
        assert archive.status_code==200 and archive.content[:2]==b'PK'


def test_csv_manifest_path_traversal_rejected(tmp_path):
    root=tmp_path/'dataset';root.mkdir();outside=tmp_path/'outside.jpg';Image.new('RGB',(5,5)).save(outside)
    (root/'labels.csv').write_text('image_path,label\n../outside.jpg,cat\n',encoding='utf-8')
    try:main.discover_images(root)
    except Exception as exc:assert 'за пределами датасета' in str(exc.detail)
    else:raise AssertionError('manifest path traversal should be rejected')
