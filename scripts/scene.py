"""Assemble the eye scene and render it.
python -m scripts.scene --rig ajar --quality test --res 960 --samples 256 --out renders/x.png
  [--parts iris,cornea,globe,lids,lashes,photographer] [--crop x0,y0,x1,y1 (fractions, origin top-left)]
  [--clay] [--fstop 8] [--exr] [--threshold 0.01] [--key-energy E] [--no-denoise] [--seed 0]
Every part is built by its own seeded module, so any part can be rebuilt alone."""
import argparse, os, sys, time, math
import bpy
from mathutils import Vector
from scripts.lib.config import *
from scripts.lib import util
from scripts.lib.camera import macro_camera
from scripts.build import iris, cornea, globe, lids, lashes, env, sclera

# Composition: frame 32 x 18 mm; iris centre 1.5 mm right of frame centre (caruncle in frame on the left),
# frame centre 0.3 mm above the iris centre.
FRAME_CENTER = (-1.5, 0.3)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rig', default='ajar'); ap.add_argument('--quality', default='test')
    ap.add_argument('--res', type=int, default=960); ap.add_argument('--samples', type=int, default=256)
    ap.add_argument('--out', required=True); ap.add_argument('--parts', default='iris,cornea,globe,lids,lashes,photographer')
    ap.add_argument('--crop', default=None); ap.add_argument('--clay', action='store_true')
    ap.add_argument('--fstop', type=float, default=FSTOP_NOMINAL); ap.add_argument('--exr', action='store_true')
    ap.add_argument('--threshold', type=float, default=0.01); ap.add_argument('--key-energy', type=float, default=None)
    ap.add_argument('--no-denoise', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--look', default='AgX - Base Contrast'); ap.add_argument('--exposure', type=float, default=0.0)
    ap.add_argument('--field', type=float, default=FIELD_W)
    ap.add_argument('--center', default=None)
    return ap.parse_args()


def clay_override(sc):
    m, nt, o = util.new_material("clay")
    d = util.node(nt, 'ShaderNodeBsdfDiffuse'); d.inputs['Color'].default_value = (0.5, 0.5, 0.5, 1)
    util.lnk(nt, d.outputs[0], o.inputs['Surface'])
    glassish = {'cornea', 'cornea_posterior', 'tearfilm', 'lens_front', 'lens_back', 'meniscus_upper', 'meniscus_lower'}
    for ob in sc.objects:
        if ob.type in ('MESH', 'CURVES') and ob.name not in glassish and not ob.name.startswith(('key', 'slot', 'lamp')):
            if ob.data.materials:
                ob.data.materials.clear()
            ob.data.materials.append(m)


def main():
    a = parse()
    parts = set(a.parts.split(','))
    sc = util.reset()
    w = a.res; h = w * 9 // 16
    util.render_settings(sc, w, h, a.samples, threshold=a.threshold, denoise=not a.no_denoise, guiding=True, seed=a.seed)
    sc.view_settings.look = a.look
    sc.view_settings.exposure = a.exposure
    t0 = time.time()
    if 'iris' in parts:
        iris.build(quality=a.quality)
    if 'cornea' in parts:
        cornea.build(nt=1024 if a.quality != 'final' else 2048)
    if 'globe' in parts:
        globe.build(sclera_mat=sclera.sclera_material() if 'vessels' not in parts or True else None)
    if 'lids' in parts:
        lids.build()
    if 'lashes' in parts:
        lashes.build()
    if 'photographer' in parts:
        env.photographer()
    rig = env.RIGS[a.rig](sc, key_energy=a.key_energy) if a.key_energy else env.RIGS[a.rig](sc)
    print(f"BUILD {time.time() - t0:.1f}s")
    if a.clay:
        clay_override(sc)
    cx, cz = FRAME_CENTER if a.center is None else map(float, a.center.split(','))
    macro_camera((cx, IRIS_REF_Y, cz), view_dir=(0, -1, 0), fstop=a.fstop, field_w=a.field,
                 focus_mm=(0, FOCUS_Y, 0))
    if a.crop:
        x0, y0, x1, y1 = map(float, a.crop.split(','))
        util.set_border(sc, x0, 1 - y1, x1, 1 - y0, crop=True)
    if a.exr:
        sc.render.image_settings.file_format = 'OPEN_EXR'      # single layer: denoised beauty, scene-linear
        sc.render.image_settings.color_depth = '32'
        sc.render.image_settings.exr_codec = 'ZIP'
        sc.render.image_settings.color_mode = 'RGBA'
    util.render(sc, a.out)


if __name__ == '__main__':
    main()
