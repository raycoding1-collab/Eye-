"""Lighting / environment rigs (one motivated key each, strong negative fill) and the photographer proxy.

All keys come from the temporal side (+X) at a grazing angle (~75-85 deg from the gaze axis): the only open
direction past brow, nose and cheek, and the angle at which the cornea throws a caustic crescent across the
anterior chamber (docs/STEP3_IRIS_CORNEA.md). Keys are area lights with real angular size so the brute-force
caustics converge. Interiors are real geometry so the corneal reflection is a correctly curved environment.
"""
import math
import numpy as np
import bpy
from mathutils import Vector
from ..lib.config import *
from ..lib import util
from ..lib.util import new_material, node, lnk, link

K_TO_RGB = {  # linear Rec.709 white points (normalised to G=1), approximate blackbody
    1900: (1.0, 0.42, 0.10), 2700: (1.0, 0.60, 0.30), 3200: (1.0, 0.69, 0.42), 3800: (1.0, 0.77, 0.55),
    4300: (1.0, 0.82, 0.64), 4800: (1.0, 0.87, 0.73), 5500: (1.0, 0.93, 0.86), 6500: (0.95, 0.97, 1.0),
    9000: (0.78, 0.86, 1.0)}


def kcol(k):
    c = K_TO_RGB[k]; m = max(c)
    return tuple(x / m for x in c)


def diffuse_mat(name, col, rough=0.8):
    m, nt, out = new_material(name)
    p = node(nt, 'ShaderNodeBsdfPrincipled'); p.inputs['Base Color'].default_value = (*col, 1)
    p.inputs['Roughness'].default_value = rough
    lnk(nt, p.outputs[0], out.inputs['Surface'])
    return m


def box(name, center, size, mat, coll=None, camera_visible=True):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    ob = bpy.context.object; ob.name = name; ob.scale = size
    bpy.ops.object.transform_apply(scale=True)
    ob.data.materials.append(mat)
    ob.visible_camera = camera_visible
    if coll is not None:
        for c in ob.users_collection: c.objects.unlink(ob)
        coll.objects.link(ob)
    return ob


def area(name, loc, target, size, size_y, energy, k, coll=None, spread=180):
    L = bpy.data.lights.new(name, 'AREA'); L.shape = 'RECTANGLE'; L.size = size; L.size_y = size_y
    L.energy = energy; L.color = kcol(k); L.spread = math.radians(spread)
    ob = bpy.data.objects.new(name, L); ob.location = loc; link(ob, coll); util.look_at(ob, target)
    return ob


def world_black(sc):
    w = bpy.data.worlds.new("world"); sc.world = w
    w.node_tree.nodes['Background'].inputs[1].default_value = 0.0
    return w


def direction(az_deg, el_deg):
    """Unit vector from the eye: az measured from the gaze axis (-Y) toward temporal (+X)."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def photographer(coll=None):
    """Camera body, macro lens, hands and photographer's head/shoulders: invisible to the camera, but present in
    reflections and as an occluder of frontal light (as in every real macro eye photograph)."""
    dark = diffuse_mat("photographer_dark", (0.025, 0.022, 0.02), 0.6)
    lensmat = diffuse_mat("lens_black", (0.01, 0.01, 0.01), 0.25)
    skin = diffuse_mat("photographer_skin", (0.32, 0.20, 0.15), 0.6)
    objs = []
    # lens: front element 150 mm from the iris, 72 mm diameter, 130 mm long
    bpy.ops.mesh.primitive_cylinder_add(radius=0.036, depth=0.13, location=(0, -0.012 - 0.15 - 0.065, 0), rotation=(math.pi / 2, 0, 0))
    objs.append(bpy.context.object); objs[-1].data.materials.append(lensmat)
    objs.append(box("cam_body", (0, -0.012 - 0.33, -0.01), (0.15, 0.08, 0.11), dark))
    objs.append(box("hand_r", (0.075, -0.30, -0.03), (0.04, 0.10, 0.09), skin))
    objs.append(box("hand_l", (-0.05, -0.24, -0.055), (0.09, 0.07, 0.035), skin))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.10, location=(0.01, -0.50, 0.03))
    objs.append(bpy.context.object); objs[-1].data.materials.append(skin)
    objs.append(box("torso", (0.0, -0.62, -0.36), (0.46, 0.26, 0.55), dark))
    for o in objs:
        o.visible_camera = False
        if coll is not None:
            for c in o.users_collection: c.objects.unlink(o)
            coll.objects.link(o)
    return objs


# --------------------------------------------------------------------------- A: AJAR
def rig_ajar(sc, coll=None, key_energy=1150.0, key_az=86.0):
    """A dark stone room. The only light: a door left ajar 2.5 m away on the temporal side, a 6 cm gap onto a
    sunlit (4300 K) courtyard wall. Far behind the viewer, a dim corridor doorway (cool daylight, ~1/300)."""
    world_black(sc)
    wall = diffuse_mat("plaster", (0.05, 0.045, 0.04), 0.9)
    floor = diffuse_mat("floor", (0.035, 0.027, 0.022), 0.6)
    door = diffuse_mat("door_wood", (0.05, 0.035, 0.025), 0.5)
    W, D, Hh = 7.0, 9.0, 4.4
    zc = Hh / 2 - 1.55                     # walls span floor (-1.55 m) to ceiling
    objs = [box("floor", (0, -1.5, -1.55), (W, D, 0.05), floor, coll), box("ceiling", (0, -1.5, Hh - 1.55), (W, D, 0.05), wall, coll),
            box("wall_back", (0, -1.5 - D / 2, zc), (W, 0.05, Hh), wall, coll), box("wall_front", (0, -1.5 + D / 2, zc), (W, 0.05, Hh), wall, coll),
            box("wall_nasal", (-W / 2, -1.5, zc), (0.05, D, Hh), wall, coll)]
    d = direction(key_az, 3) * 2.5
    gx = d.x  # temporal wall plane at x = gx (door in it)
    gap_y, gap_w, door_w = d.y, 0.06, 0.9
    # temporal wall with a doorway, door panel standing almost closed (6 cm gap on its hinge-free side)
    objs += [box("wall_temporal_a", (gx + 0.03, gap_y - 0.45 - door_w / 2 - 2.0, zc), (0.05, 4.0, Hh), wall, coll),
             box("wall_temporal_b", (gx + 0.03, gap_y + 0.45 + 2.5, zc), (0.05, 5.0, Hh), wall, coll),
             box("door_lintel", (gx + 0.03, gap_y, 0.55 + (Hh - 2.1) / 2), (0.05, door_w + 0.1, Hh - 2.1), wall, coll),
             box("door_panel", (gx - 0.01, gap_y - gap_w / 2 - (door_w - gap_w) / 2, -0.5), (0.04, door_w - gap_w, 2.1), door, coll)]
    # sunlit courtyard wall seen through the gap: the key
    # only a 1.2 m band of the courtyard wall is in sun (eye level +-): that patch, seen through the gap, is the key
    key = area("key_gap", (gx + 0.06, gap_y + 0.0, 0.0), (gx - 1, gap_y, 0.0), gap_w, 1.0, key_energy * 0.5, 4300, coll, spread=150)
    key.rotation_euler = (0, math.radians(-90), 0)
    key.rotation_euler = Vector((-1, 0, 0)).to_track_quat('-Z', 'Y').to_euler()
    # floor stripe of sunlight is produced naturally by the key through the gap
    # corridor doorway far behind the viewer (frontal, -Y), cool, very dim
    # a tall archway at the end of the hall far behind the viewer (overcast daylight): in the cornea it frames the
    # photographer's silhouette over the pupil
    # Placed up and slightly temporal (~21 deg off the lens axis): its reflection is a natural catchlight ~1.4 mm
    # up-right of the corneal apex, overlapping the pupil edge; the photographer's head nicks its lower-left corner.
    corr = archway((0.9, -1.5 - D / 2 + 0.08, 1.35), 1.4, 1.25, 4.2, coll)
    return {'key': key, 'fill': corr}


def archway(center, w, h, radiance, coll=None):
    """An open archway at the end of the hall: overcast sky above a dark distant horizon, a few dark verticals
    (trees, posts), a dark frame. Emissive geometry (a window to the outdoors), mean radiance ~ `radiance`."""
    cx, cy, cz = center
    V = [(cx - w / 2, cy, cz - h / 2), (cx + w / 2, cy, cz - h / 2), (cx + w / 2, cy, cz + h / 2), (cx - w / 2, cy, cz + h / 2)]
    me = bpy.data.meshes.new("archway"); me.from_pydata(V, [], [(0, 3, 2, 1)]); me.update()   # winding -> normal +Y
    uvl = me.uv_layers.new(name="UVMap")
    for li, vi in enumerate(me.polygons[0].vertices):
        uvl.data[li].uv = ((V[vi][0] - (cx - w / 2)) / w, (V[vi][2] - (cz - h / 2)) / h)
    ob = bpy.data.objects.new("archway", me); link(ob, None)
    m, nt, out = new_material("archway_view")
    tc = node(nt, 'ShaderNodeTexCoord')
    sep = node(nt, 'ShaderNodeSeparateXYZ'); lnk(nt, tc.outputs['UV'], sep.inputs[0])
    sky = node(nt, 'ShaderNodeValToRGB'); cr = sky.color_ramp
    cr.elements[0].position = 0.0; cr.elements[0].color = (0.02, 0.018, 0.016, 1)       # ground in shade
    cr.elements[1].position = 1.0; cr.elements[1].color = (4.8, 4.9, 5.0, 1)           # bright overcast sky
    for pos, col in [(0.36, (0.04, 0.035, 0.03, 1)), (0.40, (6.0, 5.9, 5.5, 1)), (0.6, (5.2, 5.2, 5.1, 1))]:
        e = cr.elements.new(pos); e.color = col
    vz = sep.outputs['Y']
    lnk(nt, vz, sky.inputs['Fac'])
    # dark verticals (tree trunks / posts) in the lower half
    vor = node(nt, 'ShaderNodeTexVoronoi', Scale=7.0, Randomness=0.9, _feature='F1')
    mp = node(nt, 'ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1.0, 0.04, 1.0)
    lnk(nt, tc.outputs['UV'], mp.inputs['Vector']); lnk(nt, mp.outputs[0], vor.inputs['Vector'])
    trunk = node(nt, 'ShaderNodeMapRange', **{'From Min': 0.03, 'From Max': 0.06, 'To Min': 0.03, 'To Max': 1.0})
    lnk(nt, vor.outputs['Distance'], trunk.inputs['Value'])
    low = node(nt, 'ShaderNodeMapRange', **{'From Min': 0.55, 'From Max': 0.75, 'To Min': 0.0, 'To Max': 1.0})
    lnk(nt, vz, low.inputs['Value'])
    tmask = node(nt, 'ShaderNodeMath', _operation='MAXIMUM'); lnk(nt, trunk.outputs[0], tmask.inputs[0]); lnk(nt, low.outputs[0], tmask.inputs[1])
    # frame: darken a 6 % border
    fx = node(nt, 'ShaderNodeMath', _operation='PINGPONG'); lnk(nt, sep.outputs['X'], fx.inputs[0]); fx.inputs[1].default_value = 0.5
    fxm = node(nt, 'ShaderNodeMapRange', **{'From Min': 0.03, 'From Max': 0.06, 'To Min': 0.0, 'To Max': 1.0}); lnk(nt, fx.outputs[0], fxm.inputs['Value'])
    fy = node(nt, 'ShaderNodeMath', _operation='PINGPONG'); lnk(nt, vz, fy.inputs[0]); fy.inputs[1].default_value = 0.5
    fym = node(nt, 'ShaderNodeMapRange', **{'From Min': 0.0, 'From Max': 0.04, 'To Min': 0.0, 'To Max': 1.0}); lnk(nt, fy.outputs[0], fym.inputs['Value'])
    fr = node(nt, 'ShaderNodeMath', _operation='MULTIPLY'); lnk(nt, fxm.outputs[0], fr.inputs[0]); lnk(nt, fym.outputs[0], fr.inputs[1])
    msk = node(nt, 'ShaderNodeMath', _operation='MULTIPLY'); lnk(nt, tmask.outputs[0], msk.inputs[0]); lnk(nt, fr.outputs[0], msk.inputs[1])
    col = node(nt, 'ShaderNodeVectorMath', _operation='SCALE'); lnk(nt, sky.outputs['Color'], col.inputs[0]); lnk(nt, msk.outputs[0], col.inputs['Scale'])
    tint = node(nt, 'ShaderNodeVectorMath', _operation='MULTIPLY'); lnk(nt, col.outputs[0], tint.inputs[0]); tint.inputs[1].default_value = kcol(5500)
    em = node(nt, 'ShaderNodeEmission', Strength=radiance * 1.6); lnk(nt, tint.outputs[0], em.inputs['Color'])
    lnk(nt, em.outputs[0], out.inputs['Surface'])
    ob.data.materials.append(m)
    if coll is not None:
        for c in ob.users_collection: c.objects.unlink(ob)
        coll.objects.link(ob)
    return ob


# --------------------------------------------------------------------------- B: SLOT
def rig_slot(sc, coll=None, key_energy=700.0):
    """A concrete bunker-like room with one long horizontal slot window at eye level on the temporal side: a band
    of low evening sky (warm sun-glow at one end, cool blue at the other). Reflection: a luminous arc around the
    temporal limbus."""
    world_black(sc)
    conc = diffuse_mat("concrete", (0.10, 0.10, 0.095), 0.85)
    W, D, Hh = 6.0, 8.0, 3.0
    d = direction(80, 0) * 2.2
    gx = d.x
    objs = [box("floor", (0, -1.0, -1.4), (W, D, 0.05), conc, coll), box("ceiling", (0, -1.0, 1.6), (W, D, 0.05), conc, coll),
            box("wall_back", (0, -1.0 - D / 2, 0.1), (W, 0.05, Hh), conc, coll), box("wall_front", (0, -1.0 + D / 2, 0.1), (W, 0.05, Hh), conc, coll),
            box("wall_nasal", (-W / 2, -1.0, 0.1), (0.05, D, Hh), conc, coll),
            box("wall_t_low", (gx + 0.03, -1.0, -0.78), (0.05, D, 1.3), conc, coll),
            box("wall_t_high", (gx + 0.03, -1.0, 0.92), (0.05, D, 1.6), conc, coll)]
    keys = []
    # slot 2.6 m long, 9 cm tall, split into 4 panels: warm sun-glow end (toward the viewer) to cooler sky
    for i, (k, e) in enumerate([(3200, 1.0), (3800, 0.55), (4800, 0.3), (6500, 0.18)]):
        yc = d.y - 0.95 + i * 0.65
        keys.append(area(f"slot_{i}", (gx + 0.06, yc, 0.075), (gx - 1, yc, 0.075), 0.09, 0.64, key_energy * e, k, coll, spread=160))
        keys[-1].rotation_euler = Vector((-1, 0, 0)).to_track_quat('-Z', 'Y').to_euler()
        keys[-1].data.size, keys[-1].data.size_y = 0.64, 0.09
    return {'key': keys[0]}


# --------------------------------------------------------------------------- C: HANGAR
def rig_hangar(sc, coll=None, key_energy=60000.0):
    """A vast dark hangar. Key: the open hangar door 18 m away on the temporal side, overcast-bright with low warm
    sun beyond (large, soft source). A row of dim sodium-free work lamps recedes overhead: in the cornea they
    form a curved string of points."""
    world_black(sc)
    conc = diffuse_mat("hangar", (0.07, 0.07, 0.07), 0.8)
    objs = [box("floor", (0, -5, -1.6), (60, 60, 0.1), conc, coll), box("roof", (0, -5, 12), (60, 60, 0.1), conc, coll)]
    d = direction(76, 6) * 18.0
    key = area("hangar_door", (d.x, d.y, d.z + 2.5), (0, 0, 0), 9.0, 7.0, key_energy, 4800, coll, spread=170)
    lamps = []
    for i in range(9):
        p = Vector((-2.0 + i * 0.25, -3.0 - i * 2.6, 6.5))
        L = bpy.data.lights.new(f"lamp_{i}", 'POINT'); L.energy = 25.0; L.shadow_soft_size = 0.12; L.color = kcol(3200)
        ob = bpy.data.objects.new(f"lamp_{i}", L); ob.location = p; link(ob, coll); lamps.append(ob)
    return {'key': key}


RIGS = {'ajar': rig_ajar, 'slot': rig_slot, 'hangar': rig_hangar}
