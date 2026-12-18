"""Eyelashes (2-3 irregular rows, tapered, curled, clumped, some crossed) and vellus hair on the lid skin.
Built from the lid frames produced by lids.lid_surface (same seeds -> same geometry)."""
import math
import numpy as np
from ..lib.config import *
from ..lib import util
from ..lib.util import new_material, node, lnk, link
from .lids import margin_frame, PROFILE_UPPER, PROFILE_LOWER, MEDIAL, LATERAL, smoothstep, skin_heightfield

SEED = 3301


def rot(v, k, ang):
    """Rodrigues rotation of vectors v (N,3) about unit axes k (N,3) by angles ang (N,)."""
    c = np.cos(ang)[:, None]; s = np.sin(ang)[:, None]
    return v * c + np.cross(k, v) * s + k * np.sum(k * v, 1)[:, None] * (1 - c)


def frame_at(frame, xq):
    x, P0, n0, b, T = frame
    f = lambda A: np.stack([np.interp(xq, x, A[:, i]) for i in range(3)], -1)
    n = f(n0); n /= np.linalg.norm(n, axis=1)[:, None]
    bb = f(b); bb -= n * np.sum(bb * n, 1)[:, None]; bb /= np.linalg.norm(bb, axis=1)[:, None]
    return f(P0), n, bb, f(T)


def lid_point(P0, n, b, a, h):
    R = np.linalg.norm(P0, axis=1)
    A = a / R
    return (R + h)[:, None] * (np.cos(A)[:, None] * n + np.sin(A)[:, None] * b)


def lash_set(upper, rng, npts=26):
    frame = margin_frame(upper)
    prof = PROFILE_UPPER if upper else PROFILE_LOWER
    # root positions along the margin: irregular spacing, sparse at the medial end
    span = LATERAL[0] - MEDIAL[0]
    xs = []
    x = MEDIAL[0] + (2.2 if upper else 3.0)
    end = LATERAL[0] - (0.9 if upper else 2.0)
    base_gap = 0.155 if upper else 0.75
    while x < end:
        u = (x - MEDIAL[0]) / span
        dens = 0.45 + 0.75 * smoothstep(0.05, 0.35, u) - 0.2 * smoothstep(0.85, 1.0, u)
        x += base_gap / dens * rng.gamma(2.2, 1 / 2.2)
        xs.append(x)
    xs = np.array(xs); n = len(xs)
    rows = rng.choice([0, 1, 2] if upper else [0, 1], n, p=[0.45, 0.38, 0.17] if upper else [0.65, 0.35])
    P0, nrm, b, T = frame_at(frame, xs)
    a_root = (0.26 + 0.13 * rows if upper else 0.40 + 0.15 * rows) + rng.normal(0, 0.03, n)
    h_root = np.interp(a_root, prof[:, 0], prof[:, 1]) - 0.06
    root = lid_point(P0, nrm, b, a_root, h_root)
    u = (xs - MEDIAL[0]) / span
    # lengths (mm): longest in the central-lateral third
    bell = np.exp(-((u - 0.58) / 0.30) ** 2)
    L = (6.0 + 2.8 * bell if upper else 2.8 + 1.6 * bell) * rng.uniform(0.75, 1.15, n)
    L *= np.where(rows == 2, 0.8, 1.0)
    # initial direction: out of the margin, slightly toward the fissure; fan toward the canthi
    d = nrm - (0.50 if upper else 0.25) * b
    d /= np.linalg.norm(d, axis=1)[:, None]
    fan = np.radians(32 if upper else 22) * (u - 0.5) * (1 if upper else -1) + np.radians(rng.normal(0, 5 if upper else 11, n))
    cross_mask = rng.random(n) < 0.08
    fan += np.where(cross_mask, np.radians(rng.choice([-1, 1], n) * rng.uniform(14, 26, n)), 0)
    d = rot(d, b, fan)
    curl_total = np.radians((rng.uniform(55, 120, n) if upper else rng.uniform(15, 60, n)))
    k = np.cross(d, b); k /= np.linalg.norm(k, axis=1)[:, None]
    lateral_bend = np.radians(rng.normal(0, 14, n))
    pts = np.zeros((n, npts, 3)); pts[:, 0] = root
    s = np.linspace(0, 1, npts)
    dirs = d.copy()
    step = L / (npts - 1)
    for i in range(1, npts):
        w = 0.6 + 0.8 * s[i]                      # curl concentrates toward the tip
        dirs = rot(dirs, k, curl_total / (npts - 1) * w / 1.0 * 0.83)
        dirs = rot(dirs, nrm, lateral_bend / (npts - 1))
        pts[:, i] = pts[:, i - 1] + dirs * step[:, None]
    # clumps: groups of 2-4 neighbours whose tips converge
    order = np.argsort(xs); i = 0
    while i < n:
        g = rng.integers(2, 6)
        idx = order[i:i + g]; i += g
        if len(idx) < 2 or rng.random() > 0.75:
            continue
        mean = pts[idx].mean(0)
        wcl = rng.uniform(0.35, 0.75) * (s ** 1.6)[None, :, None]
        pts[idx] = pts[idx] * (1 - wcl) + mean[None] * wcl
    r0 = (rng.uniform(0.045, 0.065, n) if upper else rng.uniform(0.026, 0.040, n))
    radii = r0[:, None] * (1 - 0.92 * s[None] ** 1.15) + 0.002
    return [p * MM for p in pts], [r * MM for r in radii]


def vellus_set(upper, rng, count=220):
    frame = margin_frame(upper)
    x = frame[0]
    xs = rng.uniform(MEDIAL[0] + 1, LATERAL[0] - 1, count)
    aa = rng.uniform(2.2, 12.0, count)
    prof = PROFILE_UPPER if upper else PROFILE_LOWER
    hh = np.interp(aa, prof[:, 0], prof[:, 1]) - 0.004
    P0, nrm, b, T = frame_at(frame, xs)
    root = lid_point(P0, nrm, b, aa, hh)
    nloc = root / np.linalg.norm(root, axis=1)[:, None]
    # lie nearly flat, pointing away from the fissure with scatter, slight lift
    ang = np.radians(rng.normal(0, 35, count))
    d = rot(b, nloc, ang); d = d + nloc * rng.uniform(0.08, 0.35, count)[:, None]
    d /= np.linalg.norm(d, axis=1)[:, None]
    L = rng.uniform(0.35, 1.1, count)
    npts = 6
    s = np.linspace(0, 1, npts)
    bend = rot(d, np.cross(d, nloc), -np.radians(rng.uniform(5, 25, count)))
    pts = root[:, None] + (d[:, None] * (1 - s[None, :, None] * 0.3) + bend[:, None] * s[None, :, None] * 0.3) * (L[:, None] * s[None])[..., None]
    r0 = rng.uniform(0.002, 0.0045, count)
    radii = r0[:, None] * (1 - 0.8 * s[None])
    return [p * MM for p in pts], [r * MM for r in radii]


def lash_material():
    m, nt, out = new_material("lash")
    h = node(nt, 'ShaderNodeBsdfHairPrincipled', _model='CHIANG', _parametrization='MELANIN')
    h.inputs['Melanin'].default_value = 0.93
    h.inputs['Melanin Redness'].default_value = 0.35
    h.inputs['Roughness'].default_value = 0.17
    h.inputs['Radial Roughness'].default_value = 0.3
    h.inputs['Coat'].default_value = 0.25
    h.inputs['IOR'].default_value = 1.55
    h.inputs['Random Roughness'].default_value = 0.2
    h.inputs['Random Color'].default_value = 0.2
    lnk(nt, h.outputs[0], out.inputs['Surface'])
    return m


def vellus_material():
    m, nt, out = new_material("vellus")
    h = node(nt, 'ShaderNodeBsdfHairPrincipled', _model='CHIANG', _parametrization='MELANIN')
    h.inputs['Melanin'].default_value = 0.35
    h.inputs['Melanin Redness'].default_value = 0.5
    h.inputs['Roughness'].default_value = 0.3
    h.inputs['Radial Roughness'].default_value = 0.4
    lnk(nt, h.outputs[0], out.inputs['Surface'])
    return m


def build(coll=None, seed=SEED, vellus=True):
    rng = np.random.default_rng(seed)
    objs = {}
    lm = lash_material()
    for upper, nm in ((True, "lashes_upper"), (False, "lashes_lower")):
        P, R = lash_set(upper, rng)
        ob = util.curves_object(nm, P, R); ob.data.materials.append(lm); link(ob, coll); objs[nm] = ob
        print(f"{nm}: {len(P)} lashes")
    if vellus:
        vm = vellus_material()
        for upper, nm in ((True, "vellus_upper"), (False, "vellus_lower")):
            P, R = vellus_set(upper, rng)
            ob = util.curves_object(nm, P, R); ob.data.materials.append(vm); link(ob, coll); objs[nm] = ob
    return objs
