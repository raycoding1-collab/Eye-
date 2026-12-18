"""Photographic finishing, all seeded:
  1. (optional) stitch overlapping horizontal strips (linear EXR) with a linear crossfade
  2. halation: highlights above a threshold, blurred (tight core + wide tail), tinted red-orange, added at a low
     level in scene-linear light (as on film, where it forms before development) - restrained, never a bloom
  3. grain: fine multiplicative (density-like) noise, strongest in the mid-tones, slightly chromatic, ~1.2 px
  4. AgX view transform + look via Blender's OCIO config -> 16-bit PNG and a JPEG preview
Usage:
  python -m scripts.post finish IN.exr OUTBASE [--halation 0.04] [--grain 0.018] [--look 'AgX - Base Contrast'] [--exposure 0]
  python -m scripts.post stitch OUT.exr STRIP0.exr STRIP1.exr ...   (strips listed top to bottom, metadata in .json)
"""
import sys, os, json, argparse
import numpy as np
import bpy
from scipy.ndimage import gaussian_filter

SEED = 77


def load_exr(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    a = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(h, w, 4)[::-1].copy()          # top-down


def save_exr(arr, path):
    h, w, _ = arr.shape
    img = bpy.data.images.new("out", w, h, alpha=True, float_buffer=True)
    img.pixels.foreach_set(arr[::-1].astype(np.float32).ravel())
    img.filepath_raw = path; img.file_format = 'OPEN_EXR'
    img.save()
    bpy.data.images.remove(img)


def stitch(out, strips):
    """Each strip EXR has a sidecar JSON {"y0": first row in the full frame, "h": rows, "W": width, "H": height}."""
    import re
    def meta_path(s):
        return s + ".json" if os.path.exists(s + ".json") else re.sub(r'_(key|fill)\.exr$', '.exr', s) + ".json"
    meta = [json.load(open(meta_path(s))) for s in strips]
    W, H = meta[0]["W"], meta[0]["H"]
    acc = np.zeros((H, W, 4), np.float64); wsum = np.zeros((H, 1, 1), np.float64)
    for s, m in zip(strips, meta):
        a = load_exr(s)
        y0, hh = m["y0"], a.shape[0]
        ov = m.get("overlap", 0)
        wgt = np.ones(hh)
        if ov:
            ramp = np.linspace(0, 1, ov + 2)[1:-1]
            if y0 > 0: wgt[:ov] = ramp
            if y0 + hh < H: wgt[-ov:] = ramp[::-1]
        acc[y0:y0 + hh] += a * wgt[:, None, None]; wsum[y0:y0 + hh] += wgt[:, None, None]
    save_exr((acc / np.maximum(wsum, 1e-9)).astype(np.float32), out)


def halation(rgb, strength, width):
    lum = rgb[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    thr = 1.0
    hi = np.clip(lum - thr, 0, None)[..., None] / np.maximum(lum, 1e-6)[..., None] * rgb[..., :3]
    k = width / 3840.0                                      # kernel sizes defined at 4K
    core = np.stack([gaussian_filter(hi[..., c], 5.0 * k) for c in range(3)], -1)
    tail = np.stack([gaussian_filter(hi[..., c], 30.0 * k) for c in range(3)], -1)
    glow = 0.6 * core + 0.4 * tail
    g = glow @ np.array([0.2126, 0.7152, 0.0722])
    tint = np.array([1.0, 0.32, 0.12])                     # halation is red-orange (base reflection into red layer)
    return rgb[..., :3] + strength * g[..., None] * tint


def vignette(rgb, stops=1.1):
    """Natural light falloff of a 100 mm macro lens at ~1:1 (cos^4 plus mechanical), ~0.8 stop in the corners."""
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (w / 2)) / np.hypot(1, h / w)
    return rgb * (2.0 ** (-stops * r ** 2.2))[..., None]


def burn(rgb, cx=0.86, cy=0.52, rx=0.10, ry=0.26, stops=0.6):
    """Darkroom burn: a soft elliptical mask (fractions of the frame) darkened by `stops`. Used on the temporal
    sclera, which faces the key directly and would otherwise compete with the iris."""
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d = ((xx / w - cx) / rx) ** 2 + ((yy / h - cy) / ry) ** 2
    m = np.exp(-d * 1.5)
    return rgb * (2.0 ** (-stops * m))[..., None]


def grain(rgb, amount, seed=SEED):
    rng = np.random.default_rng(seed)
    h, w, _ = rgb.shape
    n = rng.normal(size=(h, w, 3)).astype(np.float32)
    n = np.stack([gaussian_filter(n[..., c], 0.55) for c in range(3)], -1)
    n /= n.std()
    mono = n.mean(-1, keepdims=True)
    n = 0.8 * mono + 0.2 * n                               # mostly luminance grain, a little chroma
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    ev = np.log2(np.maximum(lum, 1e-5) / 0.18)
    resp = np.exp(-0.5 * ((ev + 0.5) / 2.8) ** 2)[..., None] * 0.85 + 0.15   # mid-tones strongest
    return rgb * np.exp(amount * resp * n)


def to_display(rgb, outbase, look, exposure):
    sc = bpy.context.scene
    sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = look; sc.view_settings.exposure = exposure
    sc.display_settings.display_device = 'sRGB'
    h, w, _ = rgb.shape
    img = bpy.data.images.new("final", w, h, alpha=False, float_buffer=True)
    rgba = np.concatenate([rgb, np.ones((h, w, 1), np.float32)], -1)
    img.pixels.foreach_set(rgba[::-1].astype(np.float32).ravel())
    s = sc.render.image_settings
    s.file_format = 'PNG'; s.color_mode = 'RGB'; s.color_depth = '16'
    img.save_render(outbase + ".png", scene=sc)
    s.file_format = 'JPEG'; s.quality = 95; s.color_depth = '8'
    img.save_render(outbase + ".jpg", scene=sc)
    bpy.data.images.remove(img)


def finish(inp, outbase, hal, gr, look, exposure, vig=True):
    a = load_exr(inp)
    rgb = a[..., :3].astype(np.float32)
    w = rgb.shape[1]
    if vig:
        rgb = burn(rgb)
        rgb = vignette(rgb)
    if hal > 0:
        rgb = halation(rgb, hal, w)
    if gr > 0:
        rgb = grain(rgb, gr * (w / 3840) ** 0.0)
    to_display(rgb.astype(np.float32), outbase, look, exposure)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'stitch':
        stitch(sys.argv[2], sys.argv[3:])
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument('cmd'); ap.add_argument('inp'); ap.add_argument('outbase')
        ap.add_argument('--halation', type=float, default=0.06); ap.add_argument('--grain', type=float, default=0.018)
        ap.add_argument('--look', default='AgX - Base Contrast'); ap.add_argument('--exposure', type=float, default=0.0)
        ap.add_argument('--no-vignette', action='store_true')
        a = ap.parse_args()
        finish(a.inp, a.outbase, a.halation, a.grain, a.look, a.exposure, not a.no_vignette)
