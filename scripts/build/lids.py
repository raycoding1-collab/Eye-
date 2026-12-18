"""Eyelids (margin with real thickness + skin), tear menisci, caruncle/plica, face proxies.

Each lid is a swept surface: for every point along the posterior margin edge (which rests on the tear film),
a cross-section profile (a, h) is wrapped over the globe: a = arc distance along the globe away from the
fissure, h = height above the globe. Point = (R + h) * (cos(a/R) n0 + sin(a/R) b), with n0 the globe normal at
the margin and b the on-globe direction away from the fissure.
Subject's LEFT eye: nasal = -X (viewer's left), temporal = +X. All mm, converted to metres.
"""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from ..lib.config import *
from ..lib import util
from ..lib.util import new_material, node, lnk, link

RF = GLOBE_R + 0.02            # tear-film sphere
MEDIAL = np.array([-14.6, -0.6])
LATERAL = np.array([12.5, 0.9])
SEED = 2207


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def beta_bump(u, a, b):
    u = np.clip(u, 1e-6, 1 - 1e-6)
    f = u ** a * (1 - u) ** b
    pk = a / (a + b)
    return f / (pk ** a * (1 - pk) ** b)


def margin_z(x, upper):
    u = np.clip((x - MEDIAL[0]) / (LATERAL[0] - MEDIAL[0]), 0, 1)
    uu = (x - MEDIAL[0]) / (LATERAL[0] - MEDIAL[0])
    zb = MEDIAL[1] + uu * (LATERAL[1] - MEDIAL[1])
    # exponents < 0.7 at the medial end give a blunt, rounded inner corner (the caruncle's U);
    # the upper lid peaks just nasal of the pupil, the lower lid is lowest just temporal of it
    if upper:
        return zb + 3.75 * beta_bump(u, 0.60, 0.75) * (1 + 0.015 * np.sin(7.0 * u + 0.4))
    f = np.clip(u, 1e-6, 1) ** 0.62 * np.clip(1 - u, 0, 1) ** 0.95 * (1 + 3.0 * u * u)   # blunt medial, acute lateral
    uu_ = np.linspace(0, 1, 2001); fm = (uu_ ** 0.62 * (1 - uu_) ** 0.95 * (1 + 3.0 * uu_ * uu_)).max()
    return zb - 5.78 * (f / fm) * (1 + 0.012 * np.sin(9.0 * u + 1.3))


RHO0, SOCK_L = 9.0, 4.0


def socket_y(rho):
    """Depth of the tear-film sphere, continued smoothly beyond rho0 = 9 mm with decreasing slope (no kink):
    the lids drape on the globe, then the skin levels off toward the canthi and orbit."""
    rho = np.asarray(rho, float)
    y0 = -math.sqrt(RF ** 2 - RHO0 ** 2); s0 = RHO0 / -y0
    t = np.clip(rho - RHO0, 0, SOCK_L)
    ext = y0 + s0 * t - 0.5 * s0 / SOCK_L * t * t
    return np.where(rho <= RHO0, -np.sqrt(np.clip(RF ** 2 - rho ** 2, 0, None)), ext)


def posterior_edge(x, upper):
    """3D posterior lid-margin edge, on the tear film (socket continuation toward the canthi)."""
    z = margin_z(x, upper)
    return np.stack([x, socket_y(np.hypot(x, z)), z], -1)


PROFILE_UPPER = np.array([
    (-0.06, -0.04), (0.0, 0.06), (0.03, 0.45), (0.06, 0.90), (0.10, 1.30), (0.15, 1.62), (0.22, 1.84),
    (0.34, 1.96), (0.55, 2.02), (0.95, 2.06), (1.6, 2.10), (2.5, 2.18), (3.5, 2.28), (5.0, 2.45),
    (6.5, 2.68), (7.8, 2.92), (8.5, 2.70), (9.2, 3.05), (10.5, 3.35), (12.5, 3.85), (15.0, 4.6)])
PROFILE_LOWER = np.array([
    (-0.06, -0.04), (0.0, 0.05), (0.05, 0.30), (0.10, 0.60), (0.16, 0.90), (0.22, 1.18), (0.30, 1.40),
    (0.42, 1.56), (0.62, 1.66), (0.95, 1.72), (1.6, 1.80), (2.5, 1.92), (3.5, 2.06), (5.0, 2.30),
    (6.5, 2.58), (8.0, 2.90), (10.0, 3.35), (12.5, 3.95), (15.0, 4.6)])


def resample_profile(P, n):
    """Arc-length resample with extra density on the margin (first ~1.1 mm)."""
    seg = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
    s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, 1, n)
    sm = s[np.searchsorted(P[:, 0], 1.05)]
    st = np.where(t < 0.45, t / 0.45 * sm, sm + (t - 0.45) / 0.55 * (s[-1] - sm))
    a = PchipInterpolator(s, P[:, 0])(st); h = PchipInterpolator(s, P[:, 1])(st)
    return a, h


def lid_surface(upper, nu=700, nprof=150, seed=SEED):
    rng = np.random.default_rng(seed + (0 if upper else 1))
    x = np.linspace(MEDIAL[0] - 6.0, LATERAL[0] + 6.0, nu)
    P0 = posterior_edge(x, upper)
    n0 = P0 / np.linalg.norm(P0, axis=1)[:, None]
    T = np.gradient(P0, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    b = np.cross(n0, T) if upper else np.cross(T, n0)
    b -= n0 * np.sum(b * n0, 1)[:, None]; b /= np.linalg.norm(b, axis=1)[:, None]
    if upper and b[nu // 2, 2] < 0: b = -b
    if (not upper) and b[nu // 2, 2] > 0: b = -b
    a, h = resample_profile(PROFILE_UPPER if upper else PROFILE_LOWER, nprof)
    u = (x - MEDIAL[0]) / (LATERAL[0] - MEDIAL[0])
    # margin thickness tapers into the canthi
    taper = 0.02 + 0.98 * smoothstep(-0.03, 0.14, u) * (1 - smoothstep(0.86, 1.03, u))
    # beyond the canthi the margin profile collapses: keep the skin portion's height, drop the margin step
    hm = np.interp(a, [0, 0.95, 2.0], [0, 1, 1])
    # gentle irregularity of the skin (lumps, sag) - low frequency
    lump = sum(rng.uniform(0.03, 0.10) * np.sin(2 * np.pi * rng.uniform(0.5, 3) * u[:, None] + rng.uniform(0, 6)
                                                 + rng.uniform(0.2, 0.8) * a[None]) for _ in range(5))
    skin_floor = 1.6 if upper else 1.4
    hc = h[None] * taper[:, None] + (1 - taper[:, None]) * np.maximum(h[None] - 1.9, 0) * 0 + \
         (1 - taper[:, None]) * skin_floor * smoothstep(0.0, 2.5, a)[None]
    H = hc + lump * smoothstep(1.2, 3.0, a)[None]
    R = np.linalg.norm(P0, axis=1)[:, None, None]
    A = a[None, :, None] / R
    pts = (R + H[..., None]) * (np.cos(A) * n0[:, None] + np.sin(A) * b[:, None])
    return pts, a, h, (x, P0, n0, b, T)


def fissure_polygon(n=1600):
    """Closed fissure outline in the frontal (x, z) plane: upper margin medial->lateral, lower lateral->medial.
    Returns points (N,2), label (1 upper / 0 lower), u along the margin (0 medial .. 1 lateral)."""
    xs = np.linspace(MEDIAL[0], LATERAL[0], n)
    up = np.stack([xs, margin_z(xs, True)], 1); lo = np.stack([xs[::-1], margin_z(xs[::-1], False)], 1)
    u = (xs - MEDIAL[0]) / (LATERAL[0] - MEDIAL[0])
    return np.vstack([up, lo]), np.r_[np.ones(n), np.zeros(n)], np.r_[u, u[::-1]]


def base_surface(x, z):
    """Skin base depth y(x, z) in mm: draped on the tear-film sphere near the eye, blending into the face
    (brow forward above, nose bridge forward medially, cheek below, temple receding laterally)."""
    rho2 = x * x + z * z
    lim = (RF - 0.6) ** 2
    yg = -np.sqrt(np.clip(RF ** 2 - np.minimum(rho2, lim), 0, None)) - 0.45 * np.sqrt(np.clip(rho2 - lim, 0, None))
    yface = (-10.2 - 0.32 * np.clip(z - 5.5, 0, None) - 0.12 * np.clip(-z - 7.0, 0, None)
             - 0.34 * np.clip(-x - 13.0, 0, None) + 0.35 * np.clip(x - 12.5, 0, None))
    return yg, yface


def skin_heightfield(res=0.045, xr=(-24.0, 20.0), zr=(-16.0, 16.5), seed=SEED):
    from scipy.spatial import cKDTree
    from matplotlib.path import Path
    rng = np.random.default_rng(seed)
    poly, lab, uu = fissure_polygon()
    xs = np.arange(xr[0], xr[1] + 1e-9, res); zs = np.arange(zr[0], zr[1] + 1e-9, res)
    X, Z = np.meshgrid(xs, zs)
    pts = np.stack([X.ravel(), Z.ravel()], 1)
    tree = cKDTree(poly)
    dist, idx = tree.query(pts)
    inside = Path(poly).contains_points(pts)
    d = np.where(inside, -dist, dist).reshape(X.shape)
    upper = lab[idx].reshape(X.shape) > 0.5
    u = uu[idx].reshape(X.shape)
    # margin profile by distance from the fissure (upper / lower)
    hu = np.interp(d, PROFILE_UPPER[:, 0], PROFILE_UPPER[:, 1], left=-0.3)
    hl = np.interp(d, PROFILE_LOWER[:, 0], PROFILE_LOWER[:, 1], left=-0.3)
    h = np.where(upper, hu, hl)
    taper = 0.35 + 0.65 * smoothstep(0.0, 0.13, u) * (1 - smoothstep(0.87, 1.0, u))
    # real margins vary along their length: thickness wanders +-12 %, never a uniform rim
    wob = sum(rng.uniform(0.03, 0.06) * np.sin(2 * np.pi * rng.uniform(1.5, 7.0) * u + rng.uniform(0, 6.3)) for _ in range(4))
    taper = taper * (1 + wob * np.where(upper, 1.0, 0.8))
    h = np.where(d < 2.0, h * taper, h * taper + (h - h * taper) * smoothstep(2.0, 5.0, d))
    # low-frequency skin irregularity + fine crinkle on the lid
    from scipy.ndimage import gaussian_filter
    lump = gaussian_filter(rng.normal(size=X.shape), sigma=40 / (res / 0.045)); lump /= lump.std()
    h = h + 0.12 * lump * smoothstep(1.0, 3.0, d)
    yg = socket_y(np.hypot(X, Z))
    # nose bridge rises medially, brow comes forward above the crease
    fwd = 0.30 * np.clip(-X - 13.0, 0, None) + 0.18 * np.clip(Z - 9.5, 0, None) * upper
    Y = yg - h - fwd
    return X, Y, Z, d, upper, u


def skin_object(name, mat, res=0.045):
    X, Y, Z, d, upper, u = skin_heightfield(res)
    NZ, NX = X.shape
    keep_v = d > -0.12
    P = np.stack([X, Y, Z], -1)
    I, J = np.meshgrid(np.arange(NZ - 1), np.arange(NX - 1), indexing='ij')
    a = I * NX + J; b = a + 1; c = a + NX + 1; e = a + NX
    quads = np.stack([a, b, c, e], -1).reshape(-1, 4)
    kv = keep_v.ravel()
    ok = kv[quads].all(1)
    quads = quads[ok]
    # front sheet (normals toward camera) + back sheet 1.6 mm behind (closes the volume for random-walk SSS)
    nverts = NZ * NX
    front = P.reshape(-1, 3)
    back = front + np.array([0, 1.6, 0])
    verts = np.vstack([front, back]) * MM
    fq = quads[:, ::-1]                                  # (x right, z up) grid -> reversed gives -Y normals
    bq = quads + nverts
    ob = util.mesh_from_arrays(name, verts, np.vstack([fq, bq]))
    util.set_point_attr(ob, "lid_a", np.r_[d.ravel(), np.full(nverts, 20.0)])
    util.set_point_attr(ob, "lid_u", np.r_[(u * (LATERAL[0] - MEDIAL[0])).ravel(), np.zeros(nverts)])
    ob.data.materials.append(mat)
    return ob


def margin_frame(upper, n=700):
    """Frame along the posterior margin edge (for lashes and menisci): x, P0, n0, b, T."""
    x = np.linspace(MEDIAL[0], LATERAL[0], n)
    P0 = posterior_edge(x, upper)
    n0 = P0 / np.linalg.norm(P0, axis=1)[:, None]
    T = np.gradient(P0, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    b = np.cross(n0, T) if upper else np.cross(T, n0)
    b -= n0 * np.sum(b * n0, 1)[:, None]; b /= np.linalg.norm(b, axis=1)[:, None]
    if upper and b[n // 2, 2] < 0: b = -b
    if (not upper) and b[n // 2, 2] > 0: b = -b
    return x, P0, n0, b, T


# ------------------------------------------------------------------ tear meniscus
def meniscus(upper, frame, name):
    """Concave water fillet between globe and the posterior lid margin (0.25 mm lower, 0.12 mm upper)."""
    x, P0, n0, b, T = frame
    hgt = 0.27 if not upper else 0.12
    k = np.linspace(0, 1, 28)
    # fillet: from the globe at a = -hgt (into the fissure) to the margin face at h = hgt, concave
    ang = k * np.pi / 2
    fa = -hgt + hgt * (1 - np.cos(ang)) * 0.0 + hgt * np.sin(ang) * 0.0
    # quarter-circle concave arc centred at (-hgt, hgt) from (-hgt, 0) to (0, hgt)
    ca = -hgt + hgt * np.sin(ang); ch = hgt - hgt * np.cos(ang)
    ca = np.r_[ca, 0.02, 0.02, -hgt - 0.02]          # close the volume: up the margin, back into the globe
    ch = np.r_[ch, hgt, -0.05, -0.05]
    ca = ca[::-1] if False else ca
    u = (x - MEDIAL[0]) / (LATERAL[0] - MEDIAL[0])
    taper = smoothstep(0.02, 0.12, u) * (1 - smoothstep(0.88, 0.98, u)) * 0.85 + 0.15
    rm = np.random.default_rng(SEED + (11 if upper else 12))
    taper = taper * (1 + sum(rm.uniform(0.08, 0.18) * np.sin(2 * np.pi * rm.uniform(1, 6) * u + rm.uniform(0, 6.3)) for _ in range(3)))
    R = np.linalg.norm(P0, axis=1)[:, None, None]
    A = (ca[None, :] * taper[:, None])[..., None] / R
    Hh = (ch[None, :] * taper[:, None])[..., None]
    pts = (R + Hh) * (np.cos(A) * n0[:, None] + np.sin(A) * b[:, None])
    P = np.transpose(pts, (1, 0, 2))
    if not upper:
        P = P[:, ::-1]
    ob = util.mesh_from_grid(name, P * MM, closed_u=False)
    return ob


def water_material():
    m, nt, out = new_material("tear_meniscus")
    g = node(nt, 'ShaderNodeBsdfGlass', IOR=AQUEOUS_IOR, Roughness=0.0)
    lp = node(nt, 'ShaderNodeLightPath'); tr = node(nt, 'ShaderNodeBsdfTransparent')
    mx = node(nt, 'ShaderNodeMixShader'); lnk(nt, lp.outputs['Is Shadow Ray'], mx.inputs[0])
    lnk(nt, g.outputs[0], mx.inputs[1]); lnk(nt, tr.outputs[0], mx.inputs[2])
    lnk(nt, mx.outputs[0], out.inputs['Surface'])
    return m


# ------------------------------------------------------------------ caruncle
def caruncle(name, seed=SEED + 5):
    rng = np.random.default_rng(seed)
    nu, nv = 96, 64
    th = np.linspace(0, 2 * np.pi, nu, endpoint=False); ph = np.linspace(0.02, np.pi - 0.02, nv)
    TH, PH = np.meshgrid(th, ph)
    rad = np.array([1.3, 1.1, 1.5])
    bump = sum(rng.uniform(0.03, 0.09) * np.sin(rng.integers(2, 7) * TH + rng.uniform(0, 6)) *
               np.sin(rng.integers(2, 6) * PH + rng.uniform(0, 6)) for _ in range(8))
    X = rad[0] * np.sin(PH) * np.cos(TH) * (1 + bump)
    Y = rad[1] * np.cos(PH) * (1 + bump)
    Z = rad[2] * np.sin(PH) * np.sin(TH) * (1 + bump)
    c = np.array([-13.3, -4.6, -0.4])
    P = np.stack([X + c[0], Y + c[1], Z + c[2]], -1)
    ob = util.mesh_from_grid(name, P * MM, closed_u=True)
    return ob


def plica(name):
    """Plica semilunaris: a thin crescent fold of conjunctiva lateral to the caruncle."""
    z = np.linspace(-3.0, 2.6, 60)
    w = np.linspace(0, 1, 12)
    Z, Wv = np.meshgrid(z, w, indexing='ij')
    xb = -11.3 + 0.25 * (Z / 3.0) ** 2
    X = xb - 1.2 * Wv
    rho2 = np.clip(X ** 2 + Z ** 2, 0, (RF - 0.2) ** 2)
    Y = -np.sqrt(RF ** 2 - rho2) - 0.12 * np.sin(np.pi * Wv) * (1 - (Z / 3.1) ** 2)
    P = np.stack([X, Y, Z], -1)
    return util.mesh_from_grid(name, P * MM, closed_u=False)


# ------------------------------------------------------------------ materials
def skin_material(name="skin", base=(0.42, 0.29, 0.235)):
    """Thin eyelid skin under raking light. Relief: a fine polygonal furrow network stretched along the lid
    (the dominant macro cue of real skin), a finer secondary network, crinkles, sparse pores. Colour: mottling,
    redness toward the margin, a few freckles, furrows slightly darker. Sheen: oily, broken by relief and noise.
    Margin ('lid_a' < ~0.5 mm): wet pink mucosa with a row of meibomian gland openings."""
    m, nt, out = new_material(name)
    tc = node(nt, 'ShaderNodeTexCoord')
    la = node(nt, 'ShaderNodeAttribute', _attribute_name="lid_a", _attribute_type='GEOMETRY')
    wet = node(nt, 'ShaderNodeMapRange', **{'From Min': 0.14, 'From Max': 0.30, 'To Min': 1.0, 'To Max': 0.0})
    lnk(nt, la.outputs['Fac'], wet.inputs['Value'])
    near = node(nt, 'ShaderNodeMapRange', **{'From Min': 0.4, 'From Max': 2.5, 'To Min': 1.0, 'To Max': 0.0})
    lnk(nt, la.outputs['Fac'], near.inputs['Value'])

    # domain warp shared by the skin networks: real furrow polygons are irregular, never a clean Voronoi tiling
    wn = node(nt, 'ShaderNodeTexNoise', Scale=3600.0, Detail=3.0, Roughness=0.55)
    lnk(nt, tc.outputs['Object'], wn.inputs['Vector'])
    wc = node(nt, 'ShaderNodeVectorMath', _operation='SUBTRACT'); lnk(nt, wn.outputs['Color'], wc.inputs[0]); wc.inputs[1].default_value = (0.5, 0.5, 0.5)
    ws = node(nt, 'ShaderNodeVectorMath', _operation='SCALE'); lnk(nt, wc.outputs[0], ws.inputs[0]); ws.inputs['Scale'].default_value = 0.00024
    wco = node(nt, 'ShaderNodeVectorMath', _operation='ADD'); lnk(nt, tc.outputs['Object'], wco.inputs[0]); lnk(nt, ws.outputs[0], wco.inputs[1])

    def vor(scale, feature, stretch=(1.0, 1.0, 1.0), rnd=1.0):
        mp = node(nt, 'ShaderNodeMapping'); mp.inputs['Scale'].default_value = stretch
        lnk(nt, wco.outputs[0], mp.inputs['Vector'])
        v = node(nt, 'ShaderNodeTexVoronoi', Scale=scale, Randomness=rnd, _feature=feature)
        lnk(nt, mp.outputs[0], v.inputs['Vector'])
        return v

    def mr(sock, a0, a1, b0, b1, interp='LINEAR'):
        r = node(nt, 'ShaderNodeMapRange', **{'From Min': a0, 'From Max': a1, 'To Min': b0, 'To Max': b1}, _interpolation_type=interp)
        lnk(nt, sock, r.inputs['Value'])
        return r.outputs[0]

    def math2(op, x, y):
        n = node(nt, 'ShaderNodeMath', _operation=op)
        for i, v in enumerate((x, y)):
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: lnk(nt, v, n.inputs[i])
        return n.outputs[0]

    f1 = vor(4300.0, 'DISTANCE_TO_EDGE', (1.0, 1.0, 1.7), 0.9)
    furrow1 = mr(f1.outputs['Distance'], 0.0, 0.11, 1.0, 0.0, 'SMOOTHSTEP')
    f2 = vor(10500.0, 'DISTANCE_TO_EDGE', (1.0, 1.0, 1.3), 1.0)
    furrow2 = mr(f2.outputs['Distance'], 0.0, 0.08, 1.0, 0.0, 'SMOOTHSTEP')
    pv = vor(3400.0, 'F1', (1.0, 1.0, 1.0), 1.0)
    pore = mr(pv.outputs['Distance'], 0.0, 0.07, 1.0, 0.0, 'SMOOTHSTEP')
    mp = node(nt, 'ShaderNodeMapping'); mp.inputs['Scale'].default_value = (700.0, 700.0, 4200.0)
    lnk(nt, tc.outputs['Object'], mp.inputs['Vector'])
    cre = node(nt, 'ShaderNodeTexNoise', Scale=1.0, Detail=6.0, Roughness=0.62, Distortion=0.6)
    lnk(nt, mp.outputs[0], cre.inputs['Vector'])
    crink = mr(cre.outputs['Fac'], 0.35, 0.65, -1.0, 1.0)
    # furrow depth varies: most polygon edges fade out, as on real lid skin (never a uniform crackle)
    fm = node(nt, 'ShaderNodeTexNoise', Scale=2200.0, Detail=3.0, Roughness=0.6)
    lnk(nt, tc.outputs['Object'], fm.inputs['Vector'])
    fmask = mr(fm.outputs['Fac'], 0.42, 0.62, 0.05, 1.0, 'SMOOTHSTEP')
    h = math2('MULTIPLY', math2('MULTIPLY', furrow1, fmask), -0.2)
    h = math2('MULTIPLY_ADD', furrow2, -0.35, ) if False else math2('ADD', h, math2('MULTIPLY', furrow2, -0.35))
    h = math2('ADD', h, math2('MULTIPLY', crink, 0.6))
    h = math2('ADD', h, math2('MULTIPLY', pore, -0.18))
    # meibomian gland openings: a row of tiny pits on the margin (lid_a 0.12-0.24)
    lu = node(nt, 'ShaderNodeAttribute', _attribute_name="lid_u", _attribute_type='GEOMETRY')
    vu = node(nt, 'ShaderNodeCombineXYZ'); lnk(nt, math2('MULTIPLY', lu.outputs['Fac'], 2.4), vu.inputs['X'])
    mv1 = node(nt, 'ShaderNodeTexVoronoi', Scale=1.0, Randomness=0.7, _feature='F1', _voronoi_dimensions='1D')
    lnk(nt, math2('MULTIPLY', lu.outputs['Fac'], 2.4), mv1.inputs['W'])
    du = math2('DIVIDE', mv1.outputs['Distance'], 2.4)                 # mm to nearest opening along the margin
    da = math2('SUBTRACT', la.outputs['Fac'], 0.20)
    dist = math2('POWER', math2('ADD', math2('MULTIPLY', du, du), math2('MULTIPLY', da, da)), 0.5)
    meib = mr(dist, 0.012, 0.03, 1.0, 0.0, 'SMOOTHSTEP')
    h = math2('ADD', h, math2('MULTIPLY', meib, -0.6))
    bstr = mr(wet.outputs[0], 0.0, 1.0, 0.55, 0.2)
    bump = node(nt, 'ShaderNodeBump', Distance=0.000035)
    lnk(nt, bstr, bump.inputs['Strength']); lnk(nt, h, bump.inputs['Height'])
    # colour
    n_bl = node(nt, 'ShaderNodeTexNoise', Scale=160.0, Detail=5.0, Roughness=0.6)
    lnk(nt, tc.outputs['Object'], n_bl.inputs['Vector'])
    blot = mr(n_bl.outputs['Fac'], 0.3, 0.7, 0.93, 1.04)
    sk = node(nt, 'ShaderNodeVectorMath', _operation='SCALE'); sk.inputs[0].default_value = base
    lnk(nt, blot, sk.inputs['Scale'])
    red = node(nt, 'ShaderNodeMix', _data_type='RGBA'); lnk(nt, math2('MULTIPLY', near.outputs[0], 0.55), red.inputs[0])
    lnk(nt, sk.outputs[0], red.inputs[6]); red.inputs[7].default_value = (0.43, 0.235, 0.205, 1)
    fr = vor(900.0, 'F1', (1.0, 1.0, 1.0), 1.0)
    frk = math2('MULTIPLY', mr(fr.outputs['Distance'], 0.0, 0.18, 1.0, 0.0, 'SMOOTHSTEP'), mr(fr.outputs['Color'], 0.0, 1.0, 0.0, 1.0))
    frk = math2('GREATER_THAN', frk, 2.0)
    frc = node(nt, 'ShaderNodeMix', _data_type='RGBA', _blend_type='MULTIPLY'); lnk(nt, math2('MULTIPLY', frk, 0.35), frc.inputs[0])
    lnk(nt, red.outputs[2], frc.inputs[6]); frc.inputs[7].default_value = (0.62, 0.48, 0.40, 1)
    fd = node(nt, 'ShaderNodeMix', _data_type='RGBA', _blend_type='MULTIPLY'); lnk(nt, math2('MULTIPLY', furrow1, 0.12), fd.inputs[0])
    lnk(nt, frc.outputs[2], fd.inputs[6]); fd.inputs[7].default_value = (0.6, 0.5, 0.48, 1)
    zr = node(nt, 'ShaderNodeValToRGB'); cr = zr.color_ramp
    cr.elements[0].position = 0.0; cr.elements[0].color = (0.50, 0.24, 0.21, 1)       # wet mucosa
    cr.elements[1].position = 1.0; cr.elements[1].color = (1, 1, 1, 0)
    for pos, c_ in [(0.14, (0.47, 0.25, 0.22, 1)), (0.26, (0.34, 0.22, 0.20, 1)),        # grey line (darker)
                    (0.32, (0.44, 0.29, 0.25, 1)), (0.55, (0.44, 0.30, 0.25, 1))]:
        e = cr.elements.new(pos); e.color = c_
    lnk(nt, la.outputs['Fac'], zr.inputs['Fac'])
    zone = mr(la.outputs['Fac'], 0.45, 0.75, 1.0, 0.0)
    col = node(nt, 'ShaderNodeMix', _data_type='RGBA')
    lnk(nt, zone, col.inputs[0]); lnk(nt, fd.outputs[2], col.inputs[6]); lnk(nt, zr.outputs['Color'], col.inputs[7])
    meibc = node(nt, 'ShaderNodeMix', _data_type='RGBA', _blend_type='MULTIPLY'); lnk(nt, math2('MULTIPLY', meib, 0.6), meibc.inputs[0])
    lnk(nt, col.outputs[2], meibc.inputs[6]); meibc.inputs[7].default_value = (0.35, 0.22, 0.2, 1)
    # roughness: oily and broken on skin, rougher in furrows; wet margin glossy
    n_r = node(nt, 'ShaderNodeTexNoise', Scale=520.0, Detail=6.0, Roughness=0.7)
    lnk(nt, tc.outputs['Object'], n_r.inputs['Vector'])
    rr = math2('ADD', mr(n_r.outputs['Fac'], 0.38, 0.62, 0.24, 0.58), math2('MULTIPLY', furrow1, 0.15))
    rmix = node(nt, 'ShaderNodeMix', _data_type='FLOAT'); lnk(nt, wet.outputs[0], rmix.inputs['Factor'])
    lnk(nt, rr, rmix.inputs['A']); rmix.inputs['B'].default_value = 0.05
    p = node(nt, 'ShaderNodeBsdfPrincipled', _subsurface_method='RANDOM_WALK_SKIN')
    lnk(nt, meibc.outputs[2], p.inputs['Base Color'])
    lnk(nt, rmix.outputs[0], p.inputs['Roughness'])
    p.inputs['Subsurface Weight'].default_value = 1.0
    p.inputs['Subsurface Radius'].default_value = (1.0, 0.42, 0.22)
    p.inputs['Subsurface Scale'].default_value = 0.00032
    p.inputs['IOR'].default_value = 1.42
    p.inputs['Specular IOR Level'].default_value = 0.62
    lnk(nt, bump.outputs[0], p.inputs['Normal'])
    lnk(nt, p.outputs[0], out.inputs['Surface'])
    return m


def caruncle_material():
    m, nt, out = new_material("caruncle")
    tc = node(nt, 'ShaderNodeTexCoord')
    n1 = node(nt, 'ShaderNodeTexNoise', Scale=3000.0, Detail=5.0, Roughness=0.6); lnk(nt, tc.outputs['Object'], n1.inputs['Vector'])
    bump = node(nt, 'ShaderNodeBump', Strength=0.12, Distance=0.00003); lnk(nt, n1.outputs['Fac'], bump.inputs['Height'])
    p = node(nt, 'ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (0.58, 0.36, 0.33, 1)
    p.inputs['Subsurface Weight'].default_value = 1.0
    p.inputs['Subsurface Radius'].default_value = (1.0, 0.3, 0.2)
    p.inputs['Subsurface Scale'].default_value = 0.0012
    p.inputs['Roughness'].default_value = 0.35
    p.inputs['Coat Weight'].default_value = 1.0
    p.inputs['Coat Roughness'].default_value = 0.03
    p.inputs['Coat IOR'].default_value = AQUEOUS_IOR
    lnk(nt, bump.outputs[0], p.inputs['Normal'])
    lnk(nt, p.outputs[0], out.inputs['Surface'])
    return m


def plica_material():
    m, nt, out = new_material("plica")
    p = node(nt, 'ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (0.58, 0.42, 0.39, 1)
    p.inputs['Subsurface Weight'].default_value = 1.0
    p.inputs['Subsurface Radius'].default_value = (1.0, 0.4, 0.3)
    p.inputs['Subsurface Scale'].default_value = 0.0006
    p.inputs['Roughness'].default_value = 0.3
    p.inputs['Coat Weight'].default_value = 1.0; p.inputs['Coat Roughness'].default_value = 0.03
    lnk(nt, p.outputs[0], out.inputs['Surface'])
    return m


# ------------------------------------------------------------------ face proxies (occlusion + reflections)
def face_proxies(coll, mat):
    objs = []
    # nose bridge on the nasal side: a slanted wall rising toward the camera
    zz = np.linspace(-20, 22, 50); tt = np.linspace(0, 1, 30)
    Z, Tt = np.meshgrid(zz, tt, indexing='ij')
    X = -17.5 - 9.0 * Tt + 0.004 * Z ** 2
    Y = -6.0 - 20.0 * Tt ** 0.8 + 0.01 * Z ** 2
    objs.append(util.mesh_from_grid("nose_proxy", np.stack([X, Y, Z], -1)[:, ::-1] * MM, closed_u=False))
    for o in objs:
        o.data.materials.append(mat); link(o, coll)
    return objs


def conjunctiva_material():
    m, nt, out = new_material("conjunctiva_fornix")
    p = node(nt, 'ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (0.50, 0.385, 0.365, 1)
    p.inputs['Subsurface Weight'].default_value = 1.0
    p.inputs['Subsurface Radius'].default_value = (1.0, 0.45, 0.35)
    p.inputs['Subsurface Scale'].default_value = 0.0004
    p.inputs['Roughness'].default_value = 0.3
    p.inputs['Coat Weight'].default_value = 1.0; p.inputs['Coat Roughness'].default_value = 0.04
    lnk(nt, p.outputs[0], out.inputs['Surface'])
    return m


def fornix(name):
    """Conjunctival fold behind the canthal corners: a sphere just outside the globe, rear part only."""
    from .cornea import build_mesh
    a = np.linspace(math.radians(62), math.radians(150), 120)
    r = 12.45 * np.sin(a); y = -12.45 * np.cos(a)
    return build_mesh(name, r, y, 256)


def build(coll=None, res=0.045):
    objs = {}
    skin = skin_material()
    ob = skin_object("periocular_skin", skin, res); link(ob, coll); objs['skin'] = ob
    for upper, nm in ((True, "upper"), (False, "lower")):
        frame = margin_frame(upper)
        me = meniscus(upper, frame, "meniscus_" + nm)
        me.data.materials.append(water_material()); link(me, coll); objs[me.name] = me
    c = caruncle("caruncle"); c.data.materials.append(caruncle_material()); link(c, coll); objs['caruncle'] = c
    f = fornix("fornix"); f.data.materials.append(conjunctiva_material()); link(f, coll); objs['fornix'] = f
    pl = plica("plica"); pl.data.materials.append(plica_material()); link(pl, coll); objs['plica'] = pl
    return objs
