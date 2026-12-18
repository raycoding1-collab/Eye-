"""Procedural iris built as real geometry (seeded, deterministic).

Layers, back to front:
  1. posterior pigment layer  - near-black surface, curls over the pupil margin as the ruff
  2. stroma shell             - closed height-displaced solid; random-walk SSS over the dark layer makes thick
                                tissue pale and thin tissue deep blue (structural colour, no blue pigment)
  3. trabecular fibres        - hair curves lying on, sunk into, or arching over the stroma (bridging crypts)
Coordinates: iris in the X-Z plane, heights measured toward the camera (-Y) from IRIS_REF_Y. All mm inside,
converted to metres for Blender.
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import PchipInterpolator
from ..lib.config import *
from ..lib import util
from ..lib.util import new_material, node, lnk, link

QUALITY = {'draft': (1024, 220), 'test': (2048, 440), 'final': (4096, 880)}
SEED = 1301
DV_MM = IRIS_ROOT_R - PUPIL_R          # mm of radius per unit v (approx.)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fbm1(rng, kmax=24, beta=1.2):
    """Periodic 1D fractal noise on [0, 2pi): returns f(theta) with unit std."""
    k = np.arange(1, kmax + 1)
    a = rng.normal(size=kmax) * k ** -beta
    ph = rng.uniform(0, 2 * np.pi, kmax)
    norm = np.sqrt(0.5 * np.sum(a * a))
    return lambda th: (np.sin(np.multiply.outer(np.asarray(th), k) + ph) @ a) / norm


class Iris:
    def __init__(self, quality='test', seed=SEED):
        self.NT, self.NV = QUALITY[quality]
        self.rng = np.random.default_rng(seed)
        self.th = np.linspace(0, 2 * np.pi, self.NT, endpoint=False)
        self.v = np.linspace(0, 1, self.NV)
        self.rv = PUPIL_R + self.v * DV_MM
        self.dth = 2 * np.pi / self.NT
        self.dv = 1.0 / (self.NV - 1)
        self._profiles()
        self._build_field()
        self._albedo()

    # ---------------------------------------------------------------- profiles
    def _profiles(self):
        rng = self.rng
        cp = np.array([(0, .37), (.03, .385), (.12, .39), (.30, .42), (.45, .38), (.62, .31), (.75, .22),
                       (.82, .13), (.87, .03), (.92, -.12), (1.0, -.45)])
        self.h0 = PchipInterpolator(cp[:, 0], cp[:, 1])(self.v)
        ct = np.array([(0, .03), (.03, .12), (.12, .22), (.30, .32), (.5, .34), (.75, .28), (.9, .14), (1.0, .03)])
        self.T = PchipInterpolator(ct[:, 0], ct[:, 1])(self.v)
        self.hbot = self.h0 - self.T
        # collarette course: wandering + irregular zig-zag
        f1 = fbm1(rng, 14, 1.3); f2 = fbm1(rng, 30, 1.0)
        phase = 23 * self.th + 1.1 * f2(self.th)
        tri = 2 * np.abs((phase / (2 * np.pi)) % 1 - 0.5) - 0.5
        self.vc = 0.25 + 0.020 * f1(self.th) + 0.018 * tri * (1 + 0.5 * f2(self.th + 1.0))
        self.vc_fn = lambda t: np.interp(np.mod(t, 2 * np.pi), np.r_[self.th, 2 * np.pi], np.r_[self.vc, self.vc[0]])
        # pupil boundary
        fp = fbm1(rng, 10, 1.4)
        self.pupil_r = PUPIL_R * (1 + PUPIL_ELLIPSE * np.cos(2 * (self.th - PUPIL_ELLIPSE_ANGLE))
                                  + 0.010 * fp(self.th))
        self.sector = fbm1(rng, 9, 1.0)       # slow brightness variation around the iris

    # ---------------------------------------------------------------- stamping
    def _stamp(self, F, v0, v1, theta_fn, hw_fn, amp_fn, mode='max'):
        """Stamp one ridge into field F (NV x NT). theta_fn(v), hw_fn(v) [mm], amp_fn(v) [mm]."""
        i0 = max(0, int(np.ceil(v0 / self.dv))); i1 = min(self.NV - 1, int(np.floor(v1 / self.dv)))
        if i1 <= i0:
            return
        I = np.arange(i0, i1 + 1); vv = self.v[I]
        c = theta_fn(vv) / self.dth
        hw = np.maximum(hw_fn(vv) / self.rv[I] / self.dth, 0.6)
        a = amp_fn(vv)
        K = int(np.ceil(hw.max())) + 1
        offs = np.arange(-K, K + 1)
        cols = np.floor(c)[:, None].astype(int) + offs[None]
        d = (cols - c[:, None]) / hw[:, None]
        val = a[:, None] * np.clip(1 - d * d, 0, None) ** 2
        rows = np.broadcast_to(I[:, None], cols.shape)
        if mode == 'max':
            np.maximum.at(F, (rows, cols % self.NT), val)
        else:
            np.add.at(F, (rows, cols % self.NT), val)

    def _meander(self, v0, amp_mm, nf=3):
        rng = self.rng
        A = amp_mm * rng.uniform(0.5, 1.0, nf) / np.arange(1, nf + 1) ** 1.1
        F = rng.uniform(0.5, 1.4, nf) * np.arange(1, nf + 1) * 1.3
        P = rng.uniform(0, 2 * np.pi, nf)
        return lambda v: (A[None] * np.sin(2 * np.pi * F[None] * (np.asarray(v)[:, None] - v0) + P[None])).sum(1)

    def _path(self, th0, v0, amp_mm, twist):
        m = self._meander(v0, amp_mm)
        rv = lambda v: PUPIL_R + np.asarray(v) * DV_MM
        return lambda v: th0 + twist * (np.asarray(v) - v0) + m(v) / rv(v)

    # ---------------------------------------------------------------- meshwork
    def _meshwork(self, ct, cr, seed, warp=0.35, width=0.22, R0=3.6):
        """Anisotropic Voronoi meshwork in (tangential, radial) mm: strands along domain-warped cell edges,
        lens-shaped holes in the cell interiors. Returns a field in about [-0.6, 1] (strands +, holes -)."""
        from scipy.spatial import cKDTree
        rng = np.random.default_rng(seed)
        NV, NT = self.NV, self.NT
        Lt = 2 * np.pi * R0
        nt_c = max(8, int(round(Lt / ct))); nr_c = int(np.ceil((DV_MM + 2 * cr) / cr))
        gi, gj = np.meshgrid(np.arange(nr_c), np.arange(nt_c), indexing='ij')
        pts_t = ((gj + rng.uniform(0.1, 0.9, gj.shape)) * (Lt / nt_c)) % Lt
        pts_r = (gi + rng.uniform(0.1, 0.9, gi.shape)) * cr - cr
        sc_t, sc_r = 1.0 / (Lt / nt_c), 1.0 / cr
        data = np.stack([pts_t.ravel() * sc_t, pts_r.ravel() * sc_r], 1)
        box = Lt * sc_t
        tree = cKDTree(np.stack([data[:, 0] % box, data[:, 1] - data[:, 1].min()], 1), boxsize=[box, 1e9])
        T = (self.th * R0)[None, :] * np.ones((NV, 1)); Rr = (self.v * DV_MM)[:, None] * np.ones((1, NT))
        # smooth domain warp (in cell units) so edges curve instead of running straight
        w1 = gaussian_filter(rng.normal(size=(NV, NT)), sigma=(NV * cr / DV_MM * 0.8, NT * ct / Lt * 2.0), mode=('nearest', 'wrap'))
        w2 = gaussian_filter(rng.normal(size=(NV, NT)), sigma=(NV * cr / DV_MM * 0.8, NT * ct / Lt * 2.0), mode=('nearest', 'wrap'))
        Tq = (T * sc_t + warp * w1 / w1.std()) % box
        Rq = Rr * sc_r + warp * w2 / w2.std() - data[:, 1].min()
        d, idx = tree.query(np.stack([Tq.ravel(), Rq.ravel()], 1), k=2)
        edge = (d[:, 1] - d[:, 0]).reshape(NV, NT)
        cellr = d[:, 0].reshape(NV, NT)
        strand = np.clip(1 - edge / width, 0, 1) ** 2
        cell_amp = rng.uniform(0.55, 1.25, len(data))[idx[:, 0]].reshape(NV, NT)
        hole = np.clip(1 - cellr / 0.45, 0, 1) ** 1.5 * rng.uniform(0.2, 1.0, len(data))[idx[:, 0]].reshape(NV, NT)
        self._last_mesh = (edge, cellr, idx[:, 0].reshape(NV, NT), data, sc_t, sc_r, R0)
        return strand * cell_amp - 0.6 * hole

    # ---------------------------------------------------------------- field
    def _build_field(self):
        rng = self.rng; NV, NT = self.NV, self.NT
        V = self.v[:, None]; VC = self.vc[None, :]
        cil = smoothstep(-0.02, 0.03, V - VC)               # 1 in ciliary zone
        pup = 1 - smoothstep(-0.04, 0.0, V - VC)            # 1 in pupillary zone
        self.cil, self.pup = cil, pup

        # 1. broad trabeculae of the ciliary zone (the deep layer), with branches
        R = np.zeros((NV, NT))
        self.ridges = []
        n_r = 120
        for k in range(n_r):
            th0 = rng.uniform(0, 2 * np.pi)
            v0 = float(self.vc_fn(th0)) + rng.uniform(-0.03, 0.02)
            v1 = rng.uniform(0.86, 0.99)
            path = self._path(th0, v0, rng.uniform(0.03, 0.12), rng.normal(0, 0.03))
            w0 = rng.uniform(0.08, 0.18); a0 = rng.uniform(0.02, 0.05)
            fw, pw = rng.uniform(1.5, 5), rng.uniform(0, 6.28)
            env = lambda v, v0=v0, v1=v1: smoothstep(v0 - 0.02, v0 + 0.06, v) * (1 - smoothstep(v1 - 0.15, v1, v))
            hw = lambda v, w0=w0, fw=fw, pw=pw: w0 * (1 + 0.3 * np.sin(2 * np.pi * fw * v + pw))
            am = lambda v, a0=a0, fw=fw, pw=pw, env=env: a0 * env(v) * (1 + 0.3 * np.sin(2 * np.pi * fw * 1.7 * v + pw * 2))
            self._stamp(R, v0, v1, path, hw, am)
            self.ridges.append((path, v0, v1, w0, a0))
            if rng.random() < 0.38:                      # Y-branch
                vb = rng.uniform(v0 + 0.06, max(v0 + 0.07, v1 - 0.12))
                vb1 = min(v1, vb + rng.uniform(0.10, 0.32))
                div = rng.choice([-1, 1]) * rng.uniform(0.4, 1.1)   # mm of lateral divergence per unit v
                bp = lambda v, path=path, vb=vb, div=div: path(v) + div * np.clip(np.asarray(v) - vb, 0, None) / (PUPIL_R + np.asarray(v) * DV_MM)
                vb1 = v1 if rng.random() < 0.6 else vb1          # most branches continue to the periphery
                envb = lambda v, vb=vb, vb1=vb1: smoothstep(vb - 0.02, vb + 0.06, v) * (1 - smoothstep(vb1 - 0.12, vb1, v))
                self._stamp(R, vb, vb1, bp, lambda v, w0=w0: 0.7 * w0 + 0 * v,
                            lambda v, a0=a0, envb=envb: 0.75 * a0 * envb(v))
                self.ridges.append((bp, vb, vb1, 0.7 * w0, 0.75 * a0))

        # 2. pupillary zone: fine, nearly straight radial fibres up to the collarette
        P = np.zeros((NV, NT))
        for k in range(150):
            th0 = rng.uniform(0, 2 * np.pi)
            vce = float(self.vc_fn(th0))
            v0 = rng.uniform(0.03, 0.07); v1 = vce - rng.uniform(-0.01, 0.04)
            path = self._path(th0, v0, rng.uniform(0.02, 0.08), rng.normal(0, 0.05))
            w0 = rng.uniform(0.014, 0.045); a0 = rng.uniform(0.008, 0.032)
            env = lambda v, v0=v0, v1=v1: smoothstep(v0, v0 + 0.02, v) * (1 - smoothstep(v1 - 0.03, v1, v))
            self._stamp(P, v0, v1, path, lambda v, w0=w0: w0 + 0 * v, lambda v, a0=a0, env=env: a0 * env(v))

        # 3. fine superficial fibrils over the ciliary zone (additive texture riding on the trabeculae)
        Fz = np.zeros((NV, NT))
        for k in range(0):
            th0 = rng.uniform(0, 2 * np.pi)
            v0 = float(self.vc_fn(th0)) + rng.uniform(0.0, 0.2); v1 = min(0.97, v0 + rng.uniform(0.3, 0.65))
            path = self._path(th0, v0, rng.uniform(0.01, 0.06), rng.normal(0, 0.03))
            w0 = rng.uniform(0.018, 0.04); a0 = rng.uniform(0.008, 0.022)
            env = lambda v, v0=v0, v1=v1: smoothstep(v0, v0 + 0.12, v) * (1 - smoothstep(v1 - 0.12, v1, v))
            self._stamp(Fz, v0, v1, path, lambda v, w0=w0: w0 + 0 * v, lambda v, a0=a0, env=env: a0 * env(v))

        # 4. collarette: thick ragged ridge with lumps
        lump = gaussian_filter(rng.normal(size=(NV, NT)), sigma=(NV * 0.012, NT * 0.004), mode=('nearest', 'wrap'))
        lump /= lump.std()
        fA = fbm1(rng, 20, 1.1); fW = fbm1(rng, 16, 1.2)
        Ac = 0.080 + 0.030 * fA(self.th)[None]
        Wc = 0.034 + 0.010 * fW(self.th)[None]
        # trabecular meshwork: coarse + fine in the ciliary zone, finer and more radial in the pupillary zone
        mc = self._meshwork(0.22, 1.1, SEED + 11, width=0.42, warp=0.5)
        mf = self._meshwork(0.08, 0.50, SEED + 12, warp=0.45, width=0.38)
        mp_ = self._meshwork(0.07, 0.28, SEED + 13, warp=0.5, width=0.36)
        self.mesh_f = mf
        C = Ac * np.exp(-np.abs((V - VC) / Wc) ** 3) * np.clip(1 + 0.2 * lump, 0.5, 1.5) * np.clip(0.75 + 0.35 * mf, 0.4, 1.2)

        rc = 0.10 * mc + 0.045 * mf + 0.6 * R - 0.045
        rp = 0.022 * mp_ + 0.5 * P - 0.012
        relief = cil * rc + (1 - cil) * rp
        relief = np.maximum(relief, C - 0.02)

        # 5. contraction furrows: broken concentric grooves in the outer ciliary zone
        for vk in (0.64, 0.71, 0.77, 0.83):
            fk = fbm1(rng, 18, 1.1); mk = fbm1(rng, 10, 1.0)
            vline = vk + 0.010 * fk(self.th)[None]
            mask = smoothstep(-0.2, 0.5, mk(self.th))[None]
            depth = rng.uniform(0.03, 0.055)
            relief -= depth * mask * np.exp(-((V - vline) / rng.uniform(0.006, 0.010)) ** 2)

        # 6. micro fibrillar texture (radially elongated noise)
        micro = gaussian_filter(rng.normal(size=(NV, NT)), sigma=(NV * 0.0025, NT * 0.0012), mode=('nearest', 'wrap'))
        relief += 0.004 * micro / micro.std()

        H = self.h0[:, None] + relief
        self.H_precrypt = H.copy()

        # 7. Fuchs crypts: selected gaps of a mid-scale meshwork, so each crypt is bounded by trabeculae
        self._meshwork(0.34, 0.95, SEED + 14, warp=0.5, width=0.3)
        edge, cellr, cid, data, sc_t, sc_r, R0m = self._last_mesh
        crng = np.random.default_rng(SEED + 15)
        ncell = len(data)
        cth = (data[:, 0] / sc_t) / R0m
        cv = (data[:, 1] / sc_r) / DV_MM
        cvc = self.vc_fn(cth)
        near = (cv > cvc + 0.02) & (cv < cvc + 0.32)
        peri = (cv > 0.55) & (cv < 0.86)
        pupz = (cv > 0.08) & (cv < cvc - 0.06)
        pick = (near & (crng.random(ncell) < 0.20)) | (peri & (crng.random(ncell) < 0.07))
        depth = crng.uniform(0.15, 0.8, ncell) ** 1.3 * pick
        inner = np.clip((0.50 - cellr) / 0.28, 0, 1) ** 0.75 * np.clip((edge - 0.06) / 0.2, 0, 1)   # rounded lens inside the cell
        Cr = depth[cid] * inner
        # fine trabeculae cross over the crypt openings (they bridge it rather than ending at its rim)
        Cr = Cr * (1 - 0.85 * np.clip(self.mesh_f, 0, 1))
        self.crypts = [(float(cth[i]), float(cv[i]), 0.3 * 0.5, 0.7 * 0.5) for i in np.nonzero(pick)[0]]
        floor = self.hbot[:, None] + 0.012
        H = H * (1 - Cr) + floor * Cr
        self.Cr = Cr

        # 8. pupillary ruff: crenellated pigment rim (geometry lip; colour handled in albedo)
        # beads at irregular spacing with random heights (crinkled, uneven pigment frill)
        rb = np.random.default_rng(SEED + 21)
        centers = np.cumsum(rb.gamma(3.0, 2 * np.pi / 150 / 3.0, 400)); centers = centers[centers < 2 * np.pi]
        bead = np.zeros_like(self.th)
        for c0, hgt, wid in zip(centers, rb.uniform(0.3, 1.0, len(centers)), rb.uniform(0.006, 0.02, len(centers))):
            dth = (self.th - c0 + np.pi) % (2 * np.pi) - np.pi
            bead = np.maximum(bead, hgt * np.exp(-(dth / wid) ** 2))
        self.lipw = 0.016 * (1 + 0.45 * fbm1(rb, 12, 1.0)(self.th))
        ruffm = 1 - smoothstep(0.0, 0.035, V)
        H -= 0.07 * (1 - smoothstep(0.0, 0.04, V))       # stroma thins and tucks under the pigment lip
        self.ruff = ruffm
        self.bead = bead

        H = np.maximum(H, self.hbot[:, None] + 0.008)
        self.H = H

    # ---------------------------------------------------------------- colour
    def _albedo(self):
        V = self.v[:, None]; VC = self.vc[None, :]
        vp = np.where(V < VC, 0.30 * V / VC, 0.30 + 0.70 * (V - VC) / (1 - VC))
        # anime-hyperreal palette: luminous ice-cyan at the pupil, vivid saturated blue, a bold near-black limbal ring
        stops = np.array([
            (0.00, .14, .58, .98), (0.20, .18, .66, 1.0), (0.30, .22, .70, 1.0), (0.36, .08, .42, .98),
            (0.55, .04, .30, .95), (0.72, .02, .16, .80), (0.84, .008, .05, .34), (0.92, .003, .012, .07),
            (1.00, .002, .004, .02)])
        alb = np.stack([np.interp(vp, stops[:, 0], stops[:, c]) for c in (1, 2, 3)], -1)
        # crest from the pre-crypt surface, so crypt rims do not read as pale halos
        smooth = gaussian_filter(self.H_precrypt, sigma=(self.NV * 0.015, self.NT * 0.006), mode=('nearest', 'wrap'))
        crest = np.clip((self.H_precrypt - smooth) / 0.05, -1, 1)
        ice = np.array([0.40, 0.80, 1.0])
        wpos = np.clip(crest, 0, 1)[..., None] * 0.18 * (1 - smoothstep(0.7, 0.9, vp))[..., None]
        # strands differ in brightness: some bundles catch more scattering tissue than others
        rv = np.random.default_rng(SEED + 9)
        vary = gaussian_filter(rv.normal(size=self.H.shape), sigma=(self.NV * 0.025, self.NT * 0.0025), mode=('nearest', 'wrap'))
        vary = np.clip(0.8 + 0.45 * vary / vary.std(), 0.25, 1.4)
        wpos = wpos * vary[..., None]
        alb = alb + wpos * (ice - alb)
        alb *= (1 + 0.45 * np.clip(crest, -1, 0))[..., None]
        alb *= (1 + 0.10 * self.sector(self.th))[None, :, None]
        # break up the comb: fibre-scale streaks (long radially, narrow around) and patchy brightness
        rs = np.random.default_rng(SEED + 7)
        streak = gaussian_filter(rs.normal(size=self.H.shape), sigma=(self.NV * 0.03, self.NT * 0.0012), mode=('nearest', 'wrap'))
        patch = gaussian_filter(rs.normal(size=self.H.shape), sigma=(self.NV * 0.05, self.NT * 0.01), mode=('nearest', 'wrap'))
        alb *= np.clip(1 + 0.16 * patch / patch.std(), 0.6, 1.4)[..., None]
        alb = alb * (1 - 0.85 * self.Cr[..., None]) + np.array([0.02, 0.045, 0.11]) * 0.85 * self.Cr[..., None]
        ruffc = np.array([0.018, 0.012, 0.010])
        alb = alb * (1 - self.ruff[..., None]) + ruffc * self.ruff[..., None]
        # two small, faint pigment flecks (real irises are never clean)
        for (t0, v0, rr, s) in [(2.15, 0.55, 0.09, 0.55), (4.9, 0.71, 0.06, 0.45)]:
            d = np.hypot((self.th[None] - t0) * (PUPIL_R + V * DV_MM), (V - v0) * DV_MM)
            m = s * (1 - smoothstep(0.5 * rr, rr, d))
            alb = alb * (1 - m[..., None]) + np.array([0.11, 0.055, 0.025]) * m[..., None]
        self.alb = np.clip(alb, 0, 1)
        self.vprime = vp

    # ---------------------------------------------------------------- geometry
    def xz(self, th, v):
        """Map (theta, v) to iris-plane coordinates (mm). Works on broadcastable arrays."""
        th = np.asarray(th); v = np.asarray(v)
        pr = np.interp(np.mod(th, 2 * np.pi), np.r_[self.th, 2 * np.pi], np.r_[self.pupil_r, self.pupil_r[0]])
        px = PUPIL_CENTER[0] + pr * np.cos(th); pz = PUPIL_CENTER[1] + pr * np.sin(th)
        rx = IRIS_ROOT_R * np.cos(th); rz = IRIS_ROOT_R * np.sin(th)
        return (1 - v) * px + v * rx, (1 - v) * pz + v * rz

    def sample(self, F, th, v):
        """Bilinear sample of a field at (theta, v) arrays (theta wraps)."""
        ci = np.mod(th, 2 * np.pi) / self.dth
        ri = np.clip(v, 0, 1) / self.dv
        Fp = np.concatenate([F, F[:, :2]], 1)
        return map_coordinates(Fp, [ri, ci], order=1, mode='nearest')

    def build_objects(self, coll=None, fibres=True):
        objs = {}
        NV, NT = self.NV, self.NT
        TH, VV = np.meshgrid(self.th, self.v)
        X, Z = self.xz(TH, VV)
        top = np.stack([X, IRIS_REF_Y - self.H, Z], -1)
        sub = max(4, NV // 110)
        bi = np.r_[np.arange(0, NV - 1, sub), NV - 1]
        Xb, Zb = X[bi], Z[bi]
        bot = np.stack([Xb, np.broadcast_to((IRIS_REF_Y - self.hbot[bi])[:, None], Xb.shape), Zb], -1)
        nbv = len(bi)
        verts = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3)]) * MM
        nt_ = NT; j = np.arange(NT); jn = (j + 1) % NT

        def grid(off, nrows, flip):
            I, J = np.meshgrid(np.arange(nrows - 1), j, indexing='ij')
            q = np.stack([off + I * nt_ + J, off + I * nt_ + (J + 1) % nt_, off + (I + 1) * nt_ + (J + 1) % nt_,
                          off + (I + 1) * nt_ + J], -1).reshape(-1, 4)
            return q[:, ::-1] if flip else q
        boff = NV * NT
        f_top = grid(0, NV, True)                      # normal toward camera (-Y)
        f_bot = grid(boff, nbv, False)                 # normal away (+Y)
        f_in = np.stack([j, jn, boff + jn, boff + j], -1)                        # pupil wall, faces pupil
        f_out = np.stack([(NV - 1) * NT + j, (NV - 1) * NT + jn, boff + (nbv - 1) * NT + jn,
                          boff + (nbv - 1) * NT + j], -1)[:, ::-1]               # root wall
        faces = np.concatenate([f_top, f_bot, f_in, f_out])
        ob = util.mesh_from_arrays("iris_stroma", verts, faces)
        # per-vertex attributes: albedo (top) ; bottom gets darkest colour
        alb = np.concatenate([self.alb.reshape(-1, 3), np.tile([0.01, 0.012, 0.02], (nbv * NT, 1))])
        util.set_point_attr(ob, "albedo", alb)
        vp = np.concatenate([self.vprime.reshape(-1), np.ones(nbv * NT)])
        util.set_point_attr(ob, "vprime", vp)
        ob.data.materials.append(stroma_material())
        link(ob, coll); objs['stroma'] = ob

        # posterior pigment layer, with a lip curling over the pupil margin
        vb = np.r_[np.linspace(-0.016, 0.045, 40), np.linspace(0.05, 1.0, 50)]
        THb, VB = np.meshgrid(self.th, vb)
        Xp, Zp = self.xz(THb, VB)
        hb = np.interp(np.clip(vb, 0, 1), self.v, self.hbot)[:, None] - 0.006 + 0 * THb
        # ruff: rolled pigment lip, ~0.1 mm wide, beaded; highest just outside the margin, rounded into the pupil
        top0 = self.H[min(self.NV - 1, int(0.045 / self.dv))][None, :]
        bead = self.bead[None, :]
        prof = np.exp(-((vb[:, None] - 0.006) / np.clip(self.lipw, 0.007, 0.03)[None, :]) ** 2)
        lip_h = top0 + 0.008 + 0.030 * bead * (0.7 + 0.6 * self.rng.random(bead.shape))
        hb = hb + (lip_h - hb) * np.clip(prof * 1.25, 0, 1) * (vb[:, None] < 0.04)
        hb = np.where(vb[:, None] < -0.006, hb - (vb[:, None] + 0.006) * 4.0 * 0 - 0.05 * smoothstep(-0.006, -0.016, vb[:, None]), hb)
        bp = np.stack([Xp, IRIS_REF_Y - hb, Zp], -1) * MM
        ob = util.mesh_from_grid("iris_pigment", bp[:, ::-1].copy())   # reversed theta -> normals toward camera
        ob.data.materials.append(pigment_material())
        link(ob, coll); objs['pigment'] = ob

        if fibres:
            objs['fibres'] = self.build_fibres(coll)
        return objs

    # ---------------------------------------------------------------- fibres
    def build_fibres(self, coll=None):
        rng = self.rng
        bridge_H = gaussian_filter(self.H_precrypt, sigma=(self.NV * 0.010, self.NT * 0.002), mode=('nearest', 'wrap'))
        polys, radii, vmid, shade, vpts = [], [], [], [], []

        def add(path, v0, v1, r0, lift, npts, follow=0.5, breaks=True):
            v1 = min(v1, 0.885)                           # stop before the periphery dives into the angle
            if v1 - v0 < 0.04:
                return
            npts = max(6, int(npts * (v1 - v0) / max(v1 - v0, 1e-6)))
            vv = np.linspace(v0, v1, npts)
            th = path(vv)
            hs = self.sample(self.H, th, vv)
            hb = self.sample(bridge_H, th, vv)
            # fibre rests on the surface, sinks into it a little, or bridges dips (crypts)
            env = np.sin(np.pi * np.clip((vv - v0) / max(v1 - v0, 1e-6), 0, 1)) ** 0.5
            fol = follow * (1 - smoothstep(0.78, 0.86, vv))
            h = np.maximum(hs, fol * hb + (1 - fol) * hs) + lift * env - r0 * 0.9 * (1 - env)
            rr = r0 * (0.6 + 0.4 * env) * (1 + 0.2 * np.sin(np.linspace(0, rng.uniform(4, 12), npts)))
            x, z = self.xz(th, vv)
            P = np.stack([x, IRIS_REF_Y - h, z], -1) * MM
            segs = [(0, npts)]
            if breaks and rng.random() < 0.3:             # fibre breaks: one gap
                g = rng.integers(npts // 4, 3 * npts // 4); gl = rng.integers(2, max(3, npts // 8))
                segs = [(0, g), (g + gl, npts)]
            for a, b in segs:
                if b - a >= 4:
                    polys.append(P[a:b]); radii.append(rr[a:b] * MM); vpts.append(vv[a:b])
                    vmid.append(float(np.mean(vv[a:b]))); shade.append(rng.uniform(0, 1))

        # ciliary-zone trabeculae riding on the broad ridges (and some between them)
        for k in range(0):
            if rng.random() < 0.7 and self.ridges:
                path0, rv0, rv1, w0, a0 = self.ridges[rng.integers(len(self.ridges))]
                off = rng.normal(0, 0.5 * w0)
                v0 = rv0 + rng.uniform(0, 0.15); v1 = min(rv1, v0 + rng.uniform(0.3, 0.7))
                path = lambda v, p=path0, off=off: p(v) + off / (PUPIL_R + np.asarray(v) * DV_MM)
            else:
                th0 = rng.uniform(0, 2 * np.pi)
                v0 = float(self.vc_fn(th0)) + rng.uniform(-0.01, 0.3); v1 = min(0.95, v0 + rng.uniform(0.1, 0.55))
                path = self._path(th0, v0, rng.uniform(0.02, 0.09), rng.normal(0, 0.035))
            if v1 - v0 < 0.05:
                continue
            r0 = rng.uniform(0.012, 0.030)
            depth_class = rng.random()
            lift = r0 * (-0.6 if depth_class < 0.4 else (0.1 if depth_class < 0.9 else 1.2)) + (rng.uniform(0.0, 0.02) if depth_class >= 0.9 else 0)
            add(path, v0, v1, r0, lift, max(8, int((v1 - v0) * 110)), follow=0.7 if depth_class >= 0.9 else 0.3)
        # bridges: short arches straddling crypts
        for (th0, v0c, hw, hl) in self.crypts:
            for b in range(0):
                tt = th0 + rng.normal(0, 0.6 * hw) / (PUPIL_R + v0c * DV_MM)
                va = v0c - hl / DV_MM * rng.uniform(1.0, 1.5); vb_ = v0c + hl / DV_MM * rng.uniform(1.0, 1.5)
                path = self._path(tt, va, rng.uniform(0.005, 0.03), rng.normal(0, 0.05))
                add(path, max(0.0, va), min(0.95, vb_), rng.uniform(0.008, 0.02), rng.uniform(0.0, 0.015),
                    max(8, int((vb_ - va) * 160)), follow=1.0, breaks=False)
        # pupillary zone: fine straight radial fibres
        for k in range(0):
            th0 = rng.uniform(0, 2 * np.pi)
            v0 = rng.uniform(0.04, 0.12); v1 = min(float(self.vc_fn(th0)) + rng.uniform(-0.06, 0.01), v0 + rng.uniform(0.06, 0.2))
            path = self._path(th0, v0, rng.uniform(0.02, 0.07), rng.normal(0, 0.06))
            r0 = rng.uniform(0.008, 0.016)
            add(path, v0, v1, r0, r0 * rng.uniform(-0.8, 0.3), max(6, int((v1 - v0) * 140)), follow=0.3)
        if not polys:
            print("iris fibres: none (stroma meshwork carries the trabeculae)")
            return None
        ob = util.curves_object("iris_fibres", polys, radii, {"vmid": vmid, "shade": shade})
        a = ob.data.attributes.new("vpt", 'FLOAT', 'POINT')
        a.data.foreach_set('value', np.concatenate(vpts).astype(np.float32))
        ob.data.materials.append(fibre_material())
        link(ob, coll)
        print(f"iris fibres: {len(polys)} curves, {sum(len(p) for p in polys)} points")
        return ob


# -------------------------------------------------------------------- materials
def stroma_material():
    m, nt, out = new_material("iris_stroma")
    at = node(nt, 'ShaderNodeAttribute', _attribute_name="albedo", _attribute_type='GEOMETRY')
    p = node(nt, 'ShaderNodeBsdfPrincipled')
    lnk(nt, at.outputs['Color'], p.inputs['Base Color'])
    p.inputs['Subsurface Weight'].default_value = 1.0
    p.inputs['Subsurface Radius'].default_value = (1.0, 0.5, 0.22)
    p.inputs['Subsurface Scale'].default_value = 0.00004
    p.inputs['Subsurface Anisotropy'].default_value = 0.4
    p.inputs['IOR'].default_value = 1.05          # tissue (~1.40) immersed in aqueous (1.336)
    p.inputs['Roughness'].default_value = 0.5
    lnk(nt, p.outputs[0], out.inputs['Surface'])
    return m


def pigment_material():
    m, nt, out = new_material("iris_pigment")
    d = node(nt, 'ShaderNodeBsdfPrincipled')
    d.inputs['Base Color'].default_value = (0.009, 0.0055, 0.0045, 1)
    d.inputs['Roughness'].default_value = 0.4
    d.inputs['IOR'].default_value = 1.05
    lnk(nt, d.outputs[0], out.inputs['Surface'])
    return m


def fibre_material():
    """Pale, translucent collagen strands. Colour follows the radial gradient but paler than the stroma."""
    m, nt, out = new_material("iris_fibre")
    at = node(nt, 'ShaderNodeAttribute', _attribute_name="vpt", _attribute_type='GEOMETRY')
    sh = node(nt, 'ShaderNodeAttribute', _attribute_name="shade", _attribute_type='GEOMETRY')
    ramp = node(nt, 'ShaderNodeValToRGB')
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0; cr.elements[0].color = (0.60, 0.75, 0.90, 1)
    cr.elements[1].position = 1.0; cr.elements[1].color = (0.004, 0.01, 0.03, 1)
    for pos, col in [(0.28, (0.62, 0.77, 0.92, 1)), (0.40, (0.42, 0.66, 0.95, 1)), (0.60, (0.20, 0.46, 0.88, 1)),
                     (0.76, (0.07, 0.22, 0.58, 1)), (0.88, (0.02, 0.06, 0.20, 1))]:
        e = cr.elements.new(pos); e.color = col
    lnk(nt, at.outputs['Fac'], ramp.inputs['Fac'])
    var = node(nt, 'ShaderNodeMapRange', **{'To Min': 0.75, 'To Max': 1.2}); lnk(nt, sh.outputs['Fac'], var.inputs['Value'])
    mul = node(nt, 'ShaderNodeVectorMath', _operation='SCALE')
    lnk(nt, ramp.outputs['Color'], mul.inputs[0]); lnk(nt, var.outputs[0], mul.inputs['Scale'])
    dif = node(nt, 'ShaderNodeBsdfDiffuse'); lnk(nt, mul.outputs['Vector'], dif.inputs['Color'])
    tr = node(nt, 'ShaderNodeBsdfTranslucent'); lnk(nt, mul.outputs['Vector'], tr.inputs['Color'])
    mix = node(nt, 'ShaderNodeMixShader', Fac=0.35)
    lnk(nt, dif.outputs[0], mix.inputs[1]); lnk(nt, tr.outputs[0], mix.inputs[2])
    lnk(nt, mix.outputs[0], out.inputs['Surface'])
    return m


def build(coll=None, quality='test', fibres=True, seed=SEED):
    ir = Iris(quality, seed)
    objs = ir.build_objects(coll, fibres)
    objs['model'] = ir
    return objs
