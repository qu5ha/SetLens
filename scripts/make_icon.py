from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "public" / "setlens.ico"


def main():
    size = 256
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Rounded slate-blue square matching SetLens brand mark (#416B83)
    d.rounded_rectangle((12, 12, size - 12, size - 12), radius=36, fill=(65, 107, 131, 255))
    # Subtle lens rings & reticle
    c = size // 2
    d.ellipse((c - 64, c - 64, c + 64, c + 64), outline=(244, 247, 249, 240), width=14)
    d.ellipse((c - 22, c - 22, c + 22, c + 22), fill=(216, 162, 126, 255))
    # Corner brackets
    for x0, y0, dx, dy in [(46, 46, 28, 28), (210, 46, -28, 28), (46, 210, 28, -28), (210, 210, -28, -28)]:
        d.line((x0, y0, x0 + dx, y0), fill=(244, 247, 249, 230), width=10)
        d.line((x0, y0, x0, y0 + dy), fill=(244, 247, 249, 230), width=10)

    im.save(OUT, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print("Created icon:", OUT)


if __name__ == "__main__":
    main()
