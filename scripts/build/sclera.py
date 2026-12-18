"""Sclera appearance: procedural vessel map (seeded) + layered colour, SSS, limbal fade.
The map lives in spherical coordinates about the gaze axis: u = azimuth phi/2pi, v = polar angle alpha in
[ALPHA0, ALPHA1]. R = superficial conjunctival vessels (sharp, red), G = deep episcleral vessels (soft, purple),
B = warm/yellow tint (corners, faint pinguecula). Cached as a 16-bit PNG under build_cache/."""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from ..lib.config import *
from ..lib.util import new_material, node, lnk, ROOT
from .globe import limbal_alpha

ALPHA0, ALPHA1 = math.radians(25), math.radians(95)
TEX_W, TEX_H = 8192, 2560
SEED = 4409
CACHE = os.path.join(ROOT, "build_cache")


def _to_px(phi, alpha):
    return (phi % (2 * np.pi)) / (2 * np.pi) * TEX_W, (alpha - ALPHA0) / (ALPHA1 - ALPHA0) * TEX_H


def _grow(rng, phi, alpha, width_mm, target_alpha, segs, depth, out, tort=1.0):
    """Grow a tortuous vessel from (phi, alpha) toward the limbus; branch into thinner vessels."""
    hd = rng.normal(0, 0.4)                       # heading: 0 = straight toward the limbus (decreasing alpha)
    step = 0.12                                   # mm
    pts = [(phi, alpha)]
    w = width_mm
    for i in range(segs):
        hd += rng.normal(0, 0.28 * tort) - 0.04 * hd
        rho = GLOBE_R * math.sin(alpha)
        da = -step * math.cos(hd) / GLOBE_R
        dp = step * math.sin(hd) / max(rho, 1e-3)
        alpha += da; phi += dp
        pts.append((phi, alpha))
        w *= 0.997
        if alpha < target_alpha or w < 0.006:
            break
        if depth < 3 and rng.random() < 0.02:
            _grow(rng, phi, alpha, w * rng.uniform(0.45, 0.75), target_alpha + rng.uniform(0, 0.05),
                  int(segs * rng.uniform(0.3, 0.7)), depth + 1, out, tort * 1.1)
            w *= 0.85
    out.append((np.array(pts), width_mm))


def vessel_map(seed=SEED):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"sclera_vessels_v2_{seed}_{TEX_W}x{TEX_H}.png")
    if os.path.exists(path):
        return path
    rng = np.random.default_rng(seed)
    ss = 2
    sup = Image.new('L', (TEX_W * ss, TEX_H * ss), 0); deep = Image.new('L', (TEX_W * ss, TEX_H * ss), 0)
    ds, dd = ImageDraw.Draw(sup), ImageDraw.Draw(deep)
    px_per_mm = TEX_H / ((ALPHA1 - ALPHA0) * GLOBE_R)
    limb = math.asin(LIMBUS_R / GLOBE_R)

    def draw(dr, vessels, gain):
        for pts, w0 in vessels:
            x, y = _to_px(pts[:, 0], pts[:, 1])
            n = len(x)
            for i in range(n - 1):
                if abs(x[i + 1] - x[i]) > TEX_W / 2:
                    continue
                wi = w0 * (1 - 0.5 * i / n)
                wpx = max(1, int(round(wi * px_per_mm * ss)))
                val = int(min(255, gain * (0.55 + 0.45 * min(1.0, wi / 0.05))))
                dr.line([(x[i] * ss, y[i] * ss), (x[i + 1] * ss, y[i + 1] * ss)], fill=val, width=wpx)

    # azimuth weighting: exposed nasal (phi = pi) and temporal (phi = 0) zones carry more visible vessels
    def az_sample():
        while True:
            p = rng.uniform(0, 2 * np.pi)
            if rng.random() < 0.35 + 0.65 * abs(math.cos(p)) ** 1.5:
                return p
    superficial, deepv = [], []
    for k in range(46):
        _grow(rng, az_sample(), rng.uniform(math.radians(72), ALPHA1), rng.uniform(0.015, 0.045),
              limb + rng.uniform(0.05, 0.30), 600, 0, superficial)
    for k in range(22):
        _grow(rng, az_sample(), rng.uniform(math.radians(68), ALPHA1), rng.uniform(0.06, 0.12),
              limb + rng.uniform(0.15, 0.40), 400, 1, deepv, tort=0.6)
    # anterior ciliary vessels: two larger ones nasally and temporally
    for p0 in (0.05, math.pi + 0.12):
        _grow(rng, p0, math.radians(68), rng.uniform(0.07, 0.10), limb + 0.06, 900, 0, superficial, tort=0.7)
    # limbal arcade: small loops just outside the limbus
    arc = []
    for k in range(110):
        p = rng.uniform(0, 2 * np.pi); a0 = limb + rng.uniform(0.01, 0.035)
        t = np.linspace(0, 1, 8)
        arc.append((np.stack([p + 0.03 * np.sin(np.pi * t) * rng.choice([-1, 1]) + 0.025 * t, a0 + 0.012 * np.sin(np.pi * t)], 1),
                    rng.uniform(0.008, 0.014)))
    draw(ds, superficial, 225); draw(ds, arc, 80); draw(dd, deepv, 200)
    sup = sup.resize((TEX_W, TEX_H), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.6))
    deep = deep.resize((TEX_W, TEX_H), Image.LANCZOS).filter(ImageFilter.GaussianBlur(5.0))
    # warm tint: rises toward the canthi (phi near 0 and pi at large alpha) + faint nasal pinguecula
    U, V = np.meshgrid(np.linspace(0, 2 * np.pi, TEX_W, endpoint=False), np.linspace(ALPHA0, ALPHA1, TEX_H))
    warm = np.clip((V - math.radians(38)) / math.radians(40), 0, 1) * (0.4 + 0.6 * np.abs(np.cos(U)))
    pg = np.exp(-(((U - math.pi) * GLOBE_R * np.sin(V)) / 1.6) ** 2 - (((V - math.radians(36)) * GLOBE_R) / 0.9) ** 2)
    warm = np.clip(warm + 0.55 * pg, 0, 1)
    rgb = np.stack([np.asarray(sup, np.float32) / 255, np.asarray(deep, np.float32) / 255, warm.astype(np.float32)], -1)
    Image.fromarray((rgb * 65535).astype(np.uint16).reshape(TEX_H, TEX_W * 3)).save(path) if False else None
    img = Image.fromarray((rgb * 255).astype(np.uint8), 'RGB')
    img.save(path)
    return path


def sclera_material(seed=SEED):
    import bpy
    path = vessel_map(seed)
    m, nt, out = new_material("sclera")
    geo = node(nt, 'ShaderNodeNewGeometry')
    sep = node(nt, 'ShaderNodeSeparateXYZ'); lnk(nt, geo.outputs['Position'], sep.inputs[0])
    # spherical coords about -Y: alpha = acos(-y/|p|), phi = atan2(z, x)
    ln = node(nt, 'ShaderNodeVectorMath', _operation='LENGTH'); lnk(nt, geo.outputs['Position'], ln.inputs[0])
    neg = node(nt, 'ShaderNodeMath', _operation='DIVIDE'); lnk(nt, sep.outputs['Y'], neg.inputs[0]); lnk(nt, ln.outputs['Value'], neg.inputs[1])
    ng = node(nt, 'ShaderNodeMath', _operation='MULTIPLY'); lnk(nt, neg.outputs[0], ng.inputs[0]); ng.inputs[1].default_value = -1
    ac = node(nt, 'ShaderNodeMath', _operation='ARCCOSINE'); lnk(nt, ng.outputs[0], ac.inputs[0])
    at = node(nt, 'ShaderNodeMath', _operation='ARCTAN2'); lnk(nt, sep.outputs['Z'], at.inputs[0]); lnk(nt, sep.outputs['X'], at.inputs[1])
    u = node(nt, 'ShaderNodeMath', _operation='MULTIPLY_ADD'); lnk(nt, at.outputs[0], u.inputs[0]); u.inputs[1].default_value = 1 / (2 * math.pi); u.inputs[2].default_value = 0.0
    uw = node(nt, 'ShaderNodeMath', _operation='FRACT'); lnk(nt, u.outputs[0], uw.inputs[0])
    v = node(nt, 'ShaderNodeMapRange', **{'From Min': ALPHA0, 'From Max': ALPHA1, 'To Min': 1.0, 'To Max': 0.0})
    lnk(nt, ac.outputs[0], v.inputs['Value'])
    uv = node(nt, 'ShaderNodeCombineXYZ'); lnk(nt, uw.outputs[0], uv.inputs['X']); lnk(nt, v.outputs[0], uv.inputs['Y'])
    tex = node(nt, 'ShaderNodeTexImage', _interpolation='Cubic', _extension='EXTEND')
    tex.image = bpy.data.images.load(path); tex.image.colorspace_settings.name = 'Non-Color'
    lnk(nt, uv.outputs[0], tex.inputs['Vector'])
    sp = node(nt, 'ShaderNodeSeparateColor'); lnk(nt, tex.outputs['Color'], sp.inputs[0])
    # base: warm off-white, greyer near the limbus (thin sclera over dark uvea)
    nearl = node(nt, 'ShaderNodeMapRange', **{'From Min': math.radians(29), 'From Max': math.radians(40), 'To Min': 1.0, 'To Max': 0.0})
    lnk(nt, ac.outputs[0], nearl.inputs['Value'])
    base = node(nt, 'ShaderNodeMix', _data_type='RGBA')
    base.inputs[6].default_value = (0.56, 0.505, 0.46, 1); base.inputs[7].default_value = (0.45, 0.44, 0.445, 1)
    lnk(nt, nearl.outputs[0], base.inputs[0])
    warm = node(nt, 'ShaderNodeMix', _data_type='RGBA', _blend_type='MULTIPLY')
    lnk(nt, sp.outputs['Blue'], warm.inputs[0]); lnk(nt, base.outputs[2], warm.inputs[6]); warm.inputs[7].default_value = (1.0, 0.86, 0.66, 1)
    # mottling
    tc = node(nt, 'ShaderNodeTexCoord')
    mot = node(nt, 'ShaderNodeTexNoise', Scale=420.0, Detail=5.0, Roughness=0.6); lnk(nt, tc.outputs['Object'], mot.inputs['Vector'])
    motr = node(nt, 'ShaderNodeMapRange', **{'To Min': 0.9, 'To Max': 1.06}); lnk(nt, mot.outputs['Fac'], motr.inputs['Value'])
    motm = node(nt, 'ShaderNodeVectorMath', _operation='SCALE'); lnk(nt, warm.outputs[2], motm.inputs[0]); lnk(nt, motr.outputs[0], motm.inputs['Scale'])
    deepm = node(nt, 'ShaderNodeMix', _data_type='RGBA', _blend_type='MULTIPLY')
    dg = node(nt, 'ShaderNodeMath', _operation='MULTIPLY'); lnk(nt, sp.outputs['Green'], dg.inputs[0]); dg.inputs[1].default_value = 0.75
    lnk(nt, dg.outputs[0], deepm.inputs[0]); lnk(nt, motm.outputs[0], deepm.inputs[6]); deepm.inputs[7].default_value = (0.78, 0.52, 0.62, 1)
    supm = node(nt, 'ShaderNodeMix', _data_type='RGBA', _blend_type='MULTIPLY')
    lnk(nt, sp.outputs['Red'], supm.inputs[0]); lnk(nt, deepm.outputs[2], supm.inputs[6]); supm.inputs[7].default_value = (0.58, 0.11, 0.09, 1)
    p = node(nt, 'ShaderNodeBsdfPrincipled')
    lnk(nt, supm.outputs[2], p.inputs['Base Color'])
    p.inputs['Subsurface Weight'].default_value = 1.0
    p.inputs['Subsurface Radius'].default_value = (1.0, 0.5, 0.32)
    p.inputs['Subsurface Scale'].default_value = 0.00035
    p.inputs['Roughness'].default_value = 0.7
    p.inputs['Specular IOR Level'].default_value = 0.0      # all gloss comes from the tear film above
    limbal_alpha(nt, p.outputs[0], out)
    return m
