# Step 1: environment, API, and render-time estimate

## Blender
- **Blender 5.3.1**, build `6dba84d904e6` (2026-12-08), installed as the official `bpy` module from PyPI
  (`scripts/setup_blender.sh`). download.blender.org and docs.blender.org are blocked by the container's
  network policy, so the API reference was generated from the build itself.
- API reference for this exact build: `docs/api/*.txt`, produced by `scripts/dump_api.py` (RNA introspection).
  Points that differ from older Blender and that this project depends on:
  - Shadow caustics (MNEE): `light.data.cycles.is_caustics_light`, `object.cycles.is_caustics_caster`,
    `object.cycles.is_caustics_receiver`, `world.cycles.is_caustics_light`.
  - Adaptive subdivision is a Subdivision-modifier option (`use_adaptive_subdivision`, `adaptive_space`,
    `adaptive_pixel_size`), and `scene.cycles.dicing_rate` / `max_subdivisions` remain.
  - Principled BSDF v2 inputs (`Subsurface Weight/Radius/Scale/IOR/Anisotropy`, `Coat *`, `Thin Film *`,
    `Diffuse Roughness`, `Transmission Dispersion *`), plus `ShaderNodeVolumeCoefficients` with MIE/Draine phases.
  - Compositor is a node group: `scene.compositing_node_group` (CompositorNodeTree). Glare node settings
    are now node inputs (Type/Quality/Threshold/Strength/Size...), not properties.
  - Colour management: `AgX` view transform with looks `AgX - Base Contrast`, `AgX - Medium High Contrast`,
    `AgX - High Contrast`, `AgX - Punchy`, etc. (the enum is dynamic; the static RNA list shows only NONE).
  - Denoiser: `OPENIMAGEDENOISE` only (no OptiX: no GPU). Sampling patterns: AUTOMATIC, TABULATED_SOBOL, BLUE_NOISE.

## Hardware
- 4 vCPU Intel Xeon @ 2.3 GHz (Sapphire Rapids class, AVX-512), 15 GiB RAM, no GPU. ~61 GB free disk.
- Cycles runs on CPU with 4 threads. OIDN denoising on CPU.

## Benchmark (`scripts/bench/bench_render.py`)
A representative mini scene at real-world scale (metres): 24 mm SSS eyeball with a limbus opening, 7.8 mm-radius
corneal cap (2.64 mm sag, IOR 1.376), displaced iris 3 mm behind the apex, area key with shadow caustics enabled,
refractive + reflective caustics, glossy-blur off, 16 bounces, adaptive sampling (0.01), OIDN, DOF.

Camera = a real 100 mm macro at ~1:1 rather than a pinhole labelled "100": entrance pupil 190 mm from the iris,
field 32 x 18 mm (pinhole-equivalent focal length 213.75 mm on a 36 mm sensor), aperture set so the
object-side NA equals f/8 at 1:1 (A/D = 1/16).

| Resolution | Samples | Time |
|---|---|---|
| 32x18 | 1 | 0.9 s (fixed overhead) |
| 384x216 | 256 | 36.0 s |
| 384x216 | 1024 | 132.9 s |
| 768x432 | 256 | 163.4 s |

Cost: about 1.6-1.9 us per pixel-sample.

## 4K estimate (3840 x 2160 = 8.29 Mpx)
| Samples | Benchmark scene | Full scene (x1.5-2.5: lashes, skin SSS, environment) |
|---|---|---|
| 512 | ~2 h | ~3-5 h |
| 1024 | ~4 h | ~6-10 h |
| 2048 | ~8 h | ~12-20 h |

Plan for the final frame: render in horizontal strips (border render, one process each) to multilayer EXR with
noisy beauty + albedo + normal, commit each strip as it finishes so a container restart loses at most one strip,
then stitch and denoise the full frame once (no tile seams). Look-dev uses cropped regions at full resolution.

Observation from the benchmark: a 128-segment cornea shows faceting rings in reflection. The production cornea
must be a dense, smooth (subdivided) surface.
