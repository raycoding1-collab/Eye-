"""Prepare a blind-test set: matched-size crops, shuffled, neutral names, no metadata.
python -m scripts.blindtest OUTDIR KEYFILE SEED IMG:x0,y0,x1,y1[:label] ...   (fractions of the image)
Crops are resized to 512x512 (square, centre region) and saved as plain RGB PNG without any text chunks."""
import json, sys, os
import numpy as np
from PIL import Image

if __name__ == '__main__':
    outdir, keyfile, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    specs = sys.argv[4:]
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(specs))
    names = [f"sample_{chr(97 + i)}.png" for i in range(len(specs))]
    key = {}
    for slot, k in enumerate(order):
        parts = specs[k].split(':')
        img, box = parts[0], parts[1]
        label = parts[2] if len(parts) > 2 else ''
        im = Image.open(img).convert('RGB')
        x0, y0, x1, y1 = map(float, box.split(','))
        W, H = im.size
        c = im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))
        s = min(c.size)
        c = c.crop(((c.width - s) // 2, (c.height - s) // 2, (c.width - s) // 2 + s, (c.height - s) // 2 + s))
        c = c.resize((512, 512), Image.LANCZOS)
        clean = Image.new('RGB', c.size); clean.putdata(list(c.getdata()))
        clean.save(os.path.join(outdir, names[slot]), optimize=True)
        key[names[slot]] = {"source": img, "box": box, "label": label}
    os.makedirs(os.path.dirname(keyfile) or '.', exist_ok=True)
    json.dump(key, open(keyfile, 'w'), indent=1)
    print("wrote", len(specs), "crops to", outdir)
