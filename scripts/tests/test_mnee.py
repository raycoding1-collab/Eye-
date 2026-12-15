"""Experiment: do Cycles shadow caustics (MNEE) light the iris through a two-surface cornea?
Usage: python -m scripts.tests.test_mnee VARIANT OUT.png   VARIANT in area|area_noMNEE_guided|point|sun|area_posttransp"""
import sys, math, bpy
import numpy as np
from mathutils import Vector
from scripts.lib.config import *
from scripts.lib import util
from scripts.lib.camera import macro_camera
from scripts.build import cornea, globe

variant, out = sys.argv[1], sys.argv[2]
sc = util.reset()
util.render_settings(sc, int(sys.argv[3]) if len(sys.argv)>3 else 640, (int(sys.argv[3])*9//16) if len(sys.argv)>3 else 360, int(sys.argv[4]) if len(sys.argv)>4 else 128, threshold=0.02, guiding=('guided' in variant))
cornea.build(mnee=('noMNEE' not in variant), posterior=('withpost' in variant), uneven=False, lens=True)
if 'nocaus' in variant: sc.cycles.caustics_refractive = False
globe.build()
# iris proxy: bowed disc, grey diffuse
nt_, nv = 512, 64
th = np.linspace(0, 2*np.pi, nt_, endpoint=False); v = np.linspace(0, 1, nv)
r = PUPIL_R + v * (IRIS_ROOT_R - PUPIL_R)
h = 0.38 * (1 - v) ** 0.7 - 0.5 * v ** 6
X = r[:, None] * np.cos(th); Z = r[:, None] * np.sin(th); Y = np.broadcast_to((IRIS_ROOT_Y - h)[:, None], X.shape)
P = np.stack([X, Y, Z], -1) * MM
iris = util.mesh_from_grid("iris_proxy", P)
iris.data.polygons.foreach_set("use_smooth", np.ones(len(iris.data.polygons), bool))
m, ntree, o = util.new_material("grey"); d = util.node(ntree, 'ShaderNodeBsdfDiffuse'); d.inputs['Color'].default_value = (0.5, 0.5, 0.5, 1)
util.lnk(ntree, d.outputs[0], o.inputs['Surface']); iris.data.materials.append(m)
iris.cycles.is_caustics_receiver = True; util.link(iris)
# a few fibre curves just above the proxy (receiver test for curves)
rng = np.random.default_rng(3); polys = []; rads = []
for k in range(40):
    t0 = rng.uniform(0, 2*np.pi); vv = np.linspace(0.3, 0.95, 40); rr = PUPIL_R + vv * (IRIS_ROOT_R - PUPIL_R)
    hh = 0.38 * (1 - vv) ** 0.7 - 0.5 * vv ** 6 + 0.04
    polys.append(np.stack([rr*np.cos(t0), IRIS_ROOT_Y - hh, rr*np.sin(t0)], -1) * MM); rads.append(np.full(40, 0.03*MM))
fib = util.curves_object("fibres_test", polys, rads); fib.data.materials.append(m); fib.cycles.is_caustics_receiver = True; util.link(fib)
# key light from temporal (+X), above, in front
import os
ANG = math.radians(float(os.environ.get('KEYANG', '52')))
kd = Vector((math.sin(ANG), -math.cos(ANG), 0.0)).normalized()
if variant.startswith('area') or variant.startswith('simple'):
    L = bpy.data.lights.new("key", 'AREA'); L.size = 0.04; L.energy = float(os.environ.get('KEYW', '3'))
elif variant == 'point':
    L = bpy.data.lights.new("key", 'POINT'); L.shadow_soft_size = 0.01; L.energy = 60
elif variant == 'sun':
    L = bpy.data.lights.new("key", 'SUN'); L.angle = math.radians(2.0); L.energy = 20
key = bpy.data.objects.new("key", L); key.location = kd * 0.5; util.link(key); util.look_at(key, (0, 0, 0))
L.cycles.is_caustics_light = ('noMNEE' not in variant)
w = bpy.data.worlds.new("w"); sc.world = w; w.node_tree.nodes['Background'].inputs[1].default_value = 0.0
macro_camera((0, IRIS_ROOT_Y, 0), view_dir=(0.05, -1, 0.03))
util.render(sc, out)
