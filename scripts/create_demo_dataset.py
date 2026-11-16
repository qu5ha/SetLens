from pathlib import Path
from PIL import Image, ImageDraw
import random

ROOT=Path(__file__).resolve().parents[1]/'demo_dataset'/'train'
random.seed(23)
palette={'cats':[(205,185,152),(120,145,162),(194,142,112)],'dogs':[(171,119,84),(210,196,159),(119,126,109)],'birds':[(118,157,177),(195,169,104),(145,130,172)]}
for cls,colors in palette.items():
    folder=ROOT/cls;folder.mkdir(parents=True,exist_ok=True)
    for i in range(8):
        im=Image.new('RGB',(192,144),(235,237,239));d=ImageDraw.Draw(im)
        bg=(random.randint(210,245),random.randint(215,242),random.randint(215,245));d.rectangle((0,0,192,144),fill=bg)
        col=colors[i%len(colors)];cx=96+random.randint(-8,8);cy=75+random.randint(-5,6)
        if cls=='birds':
            d.ellipse((cx-24,cy-18,cx+23,cy+17),fill=col,outline=(58,66,72),width=2);d.polygon([(cx+18,cy-2),(cx+39,cy+5),(cx+18,cy+8)],fill=(190,135,71));d.ellipse((cx+7,cy-11,cx+12,cy-6),fill=(25,30,34));d.line((cx-3,cy+16,cx-7,cy+37),fill=(72,65,55),width=3)
        else:
            d.ellipse((cx-31,cy-14,cx+31,cy+39),fill=col,outline=(58,66,72),width=2);d.ellipse((cx-23,cy-41,cx+23,cy+4),fill=col,outline=(58,66,72),width=2)
            if cls=='cats':d.polygon([(cx-22,cy-24),(cx-20,cy-54),(cx-2,cy-34)],fill=col,outline=(58,66,72));d.polygon([(cx+2,cy-34),(cx+22,cy-54),(cx+22,cy-22)],fill=col,outline=(58,66,72))
            else:d.ellipse((cx-19,cy-54,cx-2,cy-37),fill=col,outline=(58,66,72));d.ellipse((cx+2,cy-54,cx+19,cy-37),fill=col,outline=(58,66,72))
            d.ellipse((cx-10,cy-24,cx-5,cy-19),fill=(30,32,34));d.ellipse((cx+5,cy-24,cx+10,cy-19),fill=(30,32,34));d.arc((cx-8,cy-18,cx+8,cy-7),0,180,fill=(50,45,43),width=2)
        # Keep controlled, small variations that make per-class baselines possible.
        for _ in range(20):
            x=random.randrange(192);y=random.randrange(144);d.point((x,y),fill=(random.randrange(256),random.randrange(256),random.randrange(256)))
        im.save(folder/f'{cls[:-1]}_{i+1:02d}.jpg',quality=88)
# An exact duplicate under another class demonstrates integrity/deduplication signals.
source=ROOT/'cats'/'cat_01.jpg';target=ROOT/'dogs'/'duplicate_from_cat.jpg';target.write_bytes(source.read_bytes())
# A damaged image exercises per-file validation error handling.
(ROOT/'birds'/'damaged_sample.jpg').write_bytes(b'not-an-image')
print(f'Demo dataset written to {ROOT.parent}')
