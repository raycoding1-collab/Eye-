"""Short film from the 4K render: exact relighting from per-light passes + a slow macro push-in.
Light is additive, so each frame is  beauty * (k(t) * key + f(t) * fill) / (key + fill)  in scene-linear light:
at k = f = 1 it is exactly the finished still. Everything else is photographic finishing per frame (lens falloff,
halation that grows with the light, fresh film grain), then AgX via Blender's OCIO, then ffmpeg (H.264).

python -m scripts.video BEAUTY.exr KEY.exr FILL.exr OUT.mp4 [--seconds 7] [--fps 24] [--size 1920]
       [--exposure -1.15] [--look 'AgX - Punchy'] [--target-x 0.542 --target-y 0.53] [--zoom 2.0]
"""
import argparse, os, shutil, subprocess, sys
import numpy as np
import bpy
from PIL import Image
from scripts.post import load_exr, vignette, halation, grain, burn


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)          # smootherstep


def resize_linear(a, w, h):
    return np.stack([np.asarray(Image.fromarray(a[..., c].astype(np.float32), 'F').resize((w, h), Image.LANCZOS))
                     for c in range(a.shape[2])], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('beauty'); ap.add_argument('key'); ap.add_argument('fill'); ap.add_argument('out')
    ap.add_argument('--seconds', type=float, default=7.0); ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--size', type=int, default=1920); ap.add_argument('--exposure', type=float, default=-1.15)
    ap.add_argument('--look', default='AgX - Punchy')
    ap.add_argument('--target-x', type=float, default=0.542); ap.add_argument('--target-y', type=float, default=0.53)
    ap.add_argument('--zoom', type=float, default=2.0)
    a = ap.parse_args()
    B = load_exr(a.beauty)[..., :3]; K = load_exr(a.key)[..., :3]; F = load_exr(a.fill)[..., :3]
    H, W, _ = B.shape
    tot = K + F
    rk = np.where(tot > 1e-6, K / np.maximum(tot, 1e-6), 0.0)      # beauty split by light
    B = burn(B)                                                   # same darkroom burn as the still
    BK = B * rk; BF = B * (1 - rk)
    ow = a.size; oh = ow * 9 // 16
    n = int(round(a.seconds * a.fps))
    tmp = os.path.splitext(a.out)[0] + "_frames"
    os.makedirs(tmp, exist_ok=True)
    sc = bpy.context.scene
    sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = a.look; sc.view_settings.exposure = a.exposure
    s = sc.render.image_settings; s.file_format = 'PNG'; s.color_mode = 'RGB'; s.color_depth = '8'
    for i in range(n):
        t = i / (n - 1)
        sec = t * a.seconds
        # light: the archway alone in the first second, then the door-gap key swells in over ~2 s
        k = smooth((sec - 1.0) / 2.2)
        # camera: slow eased push-in toward the pupil
        z = 1.0 + (a.zoom - 1.0) * smooth(sec / a.seconds * 1.05)
        cw, ch = W / z, H / z
        cx = W / 2 + (a.target_x * W - W / 2) * smooth(sec / a.seconds)
        cy = H / 2 + (a.target_y * H - H / 2) * smooth(sec / a.seconds)
        x0 = int(np.clip(cx - cw / 2, 0, W - cw)); y0 = int(np.clip(cy - ch / 2, 0, H - ch))
        x1 = x0 + int(cw); y1 = y0 + int(ch)
        frame = BF[y0:y1, x0:x1] + k * BK[y0:y1, x0:x1]
        frame = resize_linear(frame, ow, oh)
        frame = vignette(frame, stops=1.1)
        frame = halation(frame, 0.02 + 0.05 * k, ow * 2)
        frame = grain(frame, 0.02, seed=1000 + i)
        img = bpy.data.images.new("f", ow, oh, alpha=False, float_buffer=True)
        rgba = np.concatenate([frame, np.ones((oh, ow, 1), np.float32)], -1)
        img.pixels.foreach_set(rgba[::-1].astype(np.float32).ravel())
        img.save_render(os.path.join(tmp, f"f_{i:04d}.png"), scene=sc)
        bpy.data.images.remove(img)
        if i % 24 == 0:
            print(f"frame {i}/{n}", flush=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i', os.path.join(tmp, 'f_%04d.png'),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    a.out], check=True)
    print("wrote", a.out)


if __name__ == '__main__':
    main()
