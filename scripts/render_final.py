"""Render the full frame as overlapping horizontal strips, one process per strip, each saved as a scene-linear EXR
(denoised by Cycles) with a JSON sidecar; strips already on disk are skipped, so the job resumes after a restart.
python -m scripts.render_final OUTDIR --res 3840 --strips 8 --overlap 48 --samples 768 [extra scene args...]
Then: python -m scripts.post stitch OUTDIR/full.exr OUTDIR/strip_*.exr ; python -m scripts.post finish ..."""
import argparse, json, os, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('outdir'); ap.add_argument('--res', type=int, default=3840); ap.add_argument('--strips', type=int, default=8)
ap.add_argument('--overlap', type=int, default=48); ap.add_argument('--samples', type=int, default=768)
ap.add_argument('--only', type=int, default=None)
a, extra = ap.parse_known_args()
W = a.res; H = W * 9 // 16
os.makedirs(a.outdir, exist_ok=True)
step = H / a.strips
for i in range(a.strips):
    if a.only is not None and i != a.only:
        continue
    y0 = max(0, int(round(i * step)) - a.overlap); y1 = min(H, int(round((i + 1) * step)) + a.overlap)
    out = os.path.join(a.outdir, f"strip_{i:02d}.exr")
    if os.path.exists(out) and os.path.exists(out + ".json"):
        print("skip", out); continue
    crop = f"0,{y0 / H},1,{y1 / H}"
    cmd = [sys.executable, '-m', 'scripts.scene', '--res', str(W), '--samples', str(a.samples), '--exr',
           '--crop', crop, '--out', out] + extra
    t = time.time()
    subprocess.run(cmd, check=True)
    json.dump({"y0": y0, "h": y1 - y0, "W": W, "H": H, "overlap": a.overlap, "seconds": time.time() - t,
               "samples": a.samples, "args": extra}, open(out + ".json", "w"))
    print(f"strip {i} rows {y0}-{y1} done in {time.time() - t:.0f}s", flush=True)
