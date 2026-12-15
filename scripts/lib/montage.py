"""Side-by-side montage with labels (PIL). Usage: python -m scripts.lib.montage OUT.png label1=img1 label2=img2 ..."""
import sys
from PIL import Image, ImageDraw, ImageFont

def montage(out, items, cols=None, scale=1.0, pad=6):
    ims = [(lab, Image.open(p).convert('RGB')) for lab, p in items]
    if scale != 1.0:
        ims = [(l, im.resize((int(im.width*scale), int(im.height*scale)), Image.LANCZOS)) for l, im in ims]
    cols = cols or len(ims)
    rows = (len(ims) + cols - 1) // cols
    w = max(im.width for _, im in ims); h = max(im.height for _, im in ims)
    M = Image.new('RGB', (cols*(w+pad)+pad, rows*(h+pad+22)+pad), (24, 24, 24))
    d = ImageDraw.Draw(M)
    try: font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except Exception: font = ImageFont.load_default()
    for i, (lab, im) in enumerate(ims):
        x = pad + (i % cols)*(w+pad); y = pad + (i // cols)*(h+pad+22)
        d.text((x+2, y+2), lab, fill=(230, 230, 230), font=font)
        M.paste(im, (x, y+22))
    M.save(out)
    return out

if __name__ == '__main__':
    out = sys.argv[1]
    items = [a.split('=', 1) for a in sys.argv[2:]]
    montage(out, items, cols=2 if len(items) > 3 else None)
