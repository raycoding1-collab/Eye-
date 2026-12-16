"""Iris tests. Usage:
python -m scripts.tests.test_iris MODE QUALITY WIDTH SAMPLES FIELD_W OUT [key_angle_deg]
MODE: clay (relief only, raking light), color (materials, no cornea), full (cornea + globe, grazing key)"""
import sys, math, os, time, bpy
import numpy as np
from mathutils import Vector
from scripts.lib.config import *
from scripts.lib import util
from scripts.lib.camera import macro_camera
from scripts.build import iris, cornea, globe

mode, quality, W, S, FW, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
ang = float(sys.argv[7]) if len(sys.argv) > 7 else 80.0
sc = util.reset()
util.render_settings(sc, W, W * 9 // 16, S, threshold=0.01, guiding=(mode == 'full'))
t = time.time()
objs = iris.build(quality=quality)
print(f"iris build {time.time()-t:.1f}s")
if mode == 'clay':
    m, nt, o = util.new_material("clay"); d = util.node(nt, 'ShaderNodeBsdfDiffuse'); d.inputs['Color'].default_value = (0.6, 0.6, 0.6, 1)
    util.lnk(nt, d.outputs[0], o.inputs['Surface'])
    for k in [k for k in ('stroma', 'pigment', 'fibres') if objs.get(k)]:
        objs[k].data.materials.clear(); objs[k].data.materials.append(m)
if mode == 'full':
    cornea.build(); globe.build()
w = bpy.data.worlds.new("w"); sc.world = w
w.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1)
w.node_tree.nodes['Background'].inputs[1].default_value = 0.02 if mode != 'full' else 0.0
if mode in ('clay', 'color'):
    kd = Vector((-0.55, -0.45, 0.70)).normalized()      # raking from upper left
    L = bpy.data.lights.new("key", 'AREA'); L.size = 0.02; L.energy = 1.2
    key = bpy.data.objects.new("key", L); key.location = Vector((0, IRIS_REF_Y * MM, 0)) + kd * 0.3; util.link(key)
    util.look_at(key, (0, IRIS_REF_Y * MM, 0))
else:
    a = math.radians(ang)
    kd = Vector((math.sin(a), -math.cos(a), 0.12)).normalized()
    L = bpy.data.lights.new("key", 'AREA'); L.shape = 'RECTANGLE'; L.size = 0.05; L.size_y = 0.3; L.energy = 30
    key = bpy.data.objects.new("key", L); key.location = kd * 0.6; util.link(key); util.look_at(key, (0, 0, 0))
cx, cz = float(os.environ.get('CX', '0')), float(os.environ.get('CZ', '0'))
macro_camera((cx, IRIS_REF_Y, cz), view_dir=(0.0, -1, 0.0), field_w=FW, focus_mm=(0, FOCUS_Y if mode == 'full' else IRIS_REF_Y - 0.4, 0))
util.render(sc, out)
