"""Review-loop renders: 100% crops of the 4K frame (640x360 each) for the regions the brief names, plus a small
full frame. Crops use the same camera as the final, so they are the final pixels.
python -m scripts.review OUTDIR [--crops pupil,tearline,...] [--samples 256] [--full 960] [extra scene args]"""
import argparse, os, subprocess, sys, time

# fractions of the frame (x0, y0, x1, y1), origin top-left; frame 30 x 16.875 mm centred at (-1.5, 0.3) mm
CROPS = {
    'pupil':        (0.460, 0.440, 0.627, 0.607),   # pupil edge, ruff, pupillary zone, collarette
    'nasal_iris':   (0.300, 0.440, 0.467, 0.607),   # caustic crescent side, crypts, limbus
    'tearline':     (0.510, 0.780, 0.677, 0.947),   # lower tear meniscus, lid margin, lower lashes
    'upper_margin': (0.450, 0.170, 0.617, 0.337),   # upper lid margin, lash roots, lash shadows on the cornea
    'caruncle':     (0.000, 0.460, 0.167, 0.627),   # caruncle, plica, medial canthus skin
    'temporal':     (0.770, 0.440, 0.937, 0.607),   # temporal sclera, key reflection, skin
}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir'); ap.add_argument('--crops', default=','.join(CROPS))
    ap.add_argument('--samples', type=int, default=256); ap.add_argument('--full', type=int, default=0)
    ap.add_argument('--full-samples', type=int, default=192)
    ap.add_argument('--finish', action='store_true', help='render EXR and apply halation + grain (no vignette)')
    a, extra = ap.parse_known_args()
    os.makedirs(a.outdir, exist_ok=True)
    if a.full:
        out = os.path.join(a.outdir, f"full_{a.full}.png")
        if not os.path.exists(out):
            subprocess.run([sys.executable, '-m', 'scripts.scene', '--res', str(a.full), '--samples', str(a.full_samples),
                            '--out', out] + extra, check=True)
    for name in a.crops.split(','):
        if not name:
            continue
        out = os.path.join(a.outdir, f"crop_{name}.png")
        if os.path.exists(out):
            continue
        x0, y0, x1, y1 = CROPS[name]
        t = time.time()
        if a.finish:
            exr = os.path.join(a.outdir, f"crop_{name}.exr")
            subprocess.run([sys.executable, '-m', 'scripts.scene', '--res', '3840', '--samples', str(a.samples), '--exr',
                            '--crop', f"{x0},{y0},{x1},{y1}", '--out', exr] + extra, check=True)
            ex = extra[extra.index('--exposure') + 1] if '--exposure' in extra else '0'
            lk = extra[extra.index('--look') + 1] if '--look' in extra else 'AgX - Base Contrast'
            subprocess.run([sys.executable, '-m', 'scripts.post', 'finish', exr, out[:-4], '--exposure', ex, '--look', lk,
                            '--no-vignette'], check=True)
        else:
            subprocess.run([sys.executable, '-m', 'scripts.scene', '--res', '3840', '--samples', str(a.samples),
                            '--crop', f"{x0},{y0},{x1},{y1}", '--out', out] + extra, check=True)
        print(f"crop {name} {time.time() - t:.0f}s", flush=True)
