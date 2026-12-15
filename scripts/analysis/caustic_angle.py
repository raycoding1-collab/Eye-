"""Ray-trace collimated light through the anterior corneal surface (IOR 1.376) onto the iris surface,
to find the key-light angle that produces a caustic crescent on the far side of the iris.
Prints irradiance along the horizontal meridian (relative to an unrefracted beam) for several angles."""
import numpy as np, sys
sys.path.insert(0, '.')
from scripts.lib.config import *
rng = np.random.default_rng(0)
R, Q, n = CORNEA_R, CORNEA_Q, CORNEA_IOR
def sag(r): return r*r/(R*(1+np.sqrt(np.clip(1-(1+Q)*r*r/(R*R), 0, None))))
def iris_y(r):
    v = np.clip((r - PUPIL_R)/(IRIS_ROOT_R - PUPIL_R), 0, 1)
    return IRIS_ROOT_Y - (0.38*(1-v)**0.7 - 0.5*v**6)
N = 2_000_000
res = {}
for deg in [50, 60, 65, 70, 75, 80, 85]:
    a = np.radians(deg)
    d = np.array([-np.sin(a), np.cos(a), 0.0])        # light travels toward -X (comes from temporal +X), into +Y
    # sample entry points uniformly over the cornea aperture disk (r < LIMBUS_R), weight by projected area
    rr = LIMBUS_R*np.sqrt(rng.random(N)); th = 2*np.pi*rng.random(N)
    x = rr*np.cos(th); z = rr*np.sin(th); y = CORNEA_APEX_Y + sag(rr)
    s = rr/np.sqrt(R*R-(1+Q)*rr*rr)                    # dy/dr
    nrm = np.stack([s*np.cos(th), -np.ones(N), s*np.sin(th)], 1); nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    cosi = -(nrm @ d)
    lit = cosi > 0
    # area weight: surface element dA = r dr dth * sqrt(1+s^2); projected = dA*cosi; uniform-disk sampling gives r dr dth
    w = np.sqrt(1+s*s)*np.clip(cosi, 0, None)
    # shadowing by the limbus/sclera rim for near-grazing: ignore (sclera is behind the corneal surface)
    eta = 1/n; k = 1 - eta*eta*(1-cosi*cosi)
    ok = lit & (k > 0)
    t = eta*d[None] + (eta*cosi - np.sqrt(np.clip(k, 0, None)))[:, None]*nrm
    # Fresnel transmittance (unpolarised)
    cost = np.sqrt(np.clip(k, 0, None)); ci = np.clip(cosi, 0, 1)
    rs = ((ci - n*cost)/(ci + n*cost))**2; rp = ((n*ci - cost)/(n*ci + cost))**2
    w = w*(1-(rs+rp)/2)*ok
    # march to iris surface (iterate: iris depth varies slowly)
    P = np.stack([x, y, z], 1); hit = np.zeros(N, bool); Ph = np.zeros_like(P)
    tt = np.zeros(N)
    for it in range(60):
        Q_ = P + tt[:, None]*t
        rq = np.hypot(Q_[:, 0], Q_[:, 2])
        f = iris_y(rq) - Q_[:, 1]
        tt += f/np.clip(t[:, 1], 1e-3, None)
    Ph = P + tt[:, None]*t; rh = np.hypot(Ph[:, 0], Ph[:, 2])
    on_iris = ok & (rh > PUPIL_R) & (rh < 5.6) & (t[:, 1] > 0)
    # histogram along horizontal meridian band |z|<0.6
    band = on_iris & (np.abs(Ph[:, 2]) < 0.6)
    bins = np.linspace(-5.6, 5.6, 29)
    h, _ = np.histogram(Ph[band, 0], bins, weights=w[band])
    # normalise: incident irradiance of an unrefracted beam on a plane normal to Y would be cos(a) per unit area
    area = (bins[1]-bins[0])*1.2
    total_area = np.pi*LIMBUS_R**2
    h = h/area/(N/total_area)/np.cos(a)
    res[deg] = h
    print(f"{deg:2d}deg  " + " ".join(f"{v:4.1f}" for v in h))
print("x(mm) " + " ".join(f"{c:4.1f}" for c in 0.5*(bins[1:]+bins[:-1])))
print("(negative x = nasal side = far side from the light; values = irradiance relative to the same beam hitting a surface square-on)")
