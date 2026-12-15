"""Shared helpers: scene reset, fast numpy->mesh/curves, materials, render settings."""
import bpy, math, os, time
import numpy as np
from mathutils import Vector
from .config import MM

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.unit_settings.system = 'METRIC'
    return sc

def link(ob, coll=None):
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob

def mesh_from_grid(name, P, closed_u=True, uv=None, smooth=True):
    """P: (NV, NU, 3) array of points in metres. Builds a quad grid; wraps in U if closed_u.
    uv: optional (NV, NU, 2). Returns object (not linked)."""
    NV, NU, _ = P.shape
    verts = P.reshape(-1, 3).astype(np.float32)
    iu = np.arange(NU if closed_u else NU - 1)
    iv = np.arange(NV - 1)
    I, J = np.meshgrid(iv, iu, indexing='ij')
    a = I * NU + J
    b = I * NU + (J + 1) % NU
    c = (I + 1) * NU + (J + 1) % NU
    d = (I + 1) * NU + J
    faces = np.stack([a, b, c, d], -1).reshape(-1, 4)
    ob = mesh_from_arrays(name, verts, faces, smooth=smooth)
    if uv is not None:
        UV = uv.reshape(-1, 2)
        ul = ob.data.uv_layers.new(name="UVMap")
        lv = faces.reshape(-1)
        luv = UV[lv].copy()
        if closed_u:  # fix seam: faces whose b/c wrap get u+1
            fu = luv.reshape(-1, 4, 2)
            wrap = (J == NU - 1).reshape(-1)
            fu[wrap, 1, 0] += 1.0; fu[wrap, 2, 0] += 1.0
            luv = fu.reshape(-1, 2)
        ul.data.foreach_set("uv", luv.astype(np.float32).ravel())
    return ob

def mesh_from_arrays(name, verts, faces, smooth=True):
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, np.float32)
    faces = np.asarray(faces, np.int32)
    nf, k = faces.shape
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(nf * k)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, nf * k, k, dtype=np.int32))
    me.update(calc_edges=True)
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(nf, bool))
    me.validate(clean_customdata=False)
    return bpy.data.objects.new(name, me)

def set_point_attr(ob, name, values, dtype='FLOAT'):
    me = ob.data
    vals = np.asarray(values, np.float32)
    if vals.ndim == 2 and vals.shape[1] in (3, 4):
        if vals.shape[1] == 3:
            vals = np.concatenate([vals, np.ones((len(vals), 1), np.float32)], 1)
        at = me.attributes.new(name, 'FLOAT_COLOR', 'POINT')
        at.data.foreach_set("color", vals.ravel())
    else:
        at = me.attributes.new(name, 'FLOAT', 'POINT')
        at.data.foreach_set("value", vals.ravel())
    return at

def curves_object(name, polylines, radii, attrs=None):
    """polylines: list of (n_i,3) arrays in metres; radii: list of (n_i,) arrays in metres.
    attrs: dict name -> per-curve float array. Returns a Curves object (not linked)."""
    cv = bpy.data.hair_curves.new(name)
    sizes = [len(p) for p in polylines]
    cv.add_curves(sizes)
    pos = np.concatenate(polylines).astype(np.float32)
    rad = np.concatenate(radii).astype(np.float32)
    cv.attributes['position'].data.foreach_set('vector', pos.ravel())
    if 'radius' not in cv.attributes:
        cv.attributes.new('radius', 'FLOAT', 'POINT')
    cv.attributes['radius'].data.foreach_set('value', rad)
    for k, v in (attrs or {}).items():
        a = cv.attributes.new(k, 'FLOAT', 'CURVE')
        a.data.foreach_set('value', np.asarray(v, np.float32))
    return bpy.data.objects.new(name, cv)

def new_material(name):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    return m, nt, out

def node(nt, typ, **inputs):
    n = nt.nodes.new(typ)
    for k, v in inputs.items():
        if k.startswith('_'):
            setattr(n, k[1:], v)
        else:
            n.inputs[k].default_value = v
    return n

def lnk(nt, a, b):
    nt.links.new(a, b)

def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

def render_settings(sc, w, h, samples, threshold=0.01, denoise=True, guiding=False, pct=100,
                    min_samples=0, seed=0):
    c = sc.cycles
    c.device = 'CPU'
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = threshold
    c.adaptive_min_samples = min_samples
    c.use_denoising = denoise
    c.denoiser = 'OPENIMAGEDENOISE'
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.denoising_prefilter = 'ACCURATE'
    c.denoising_quality = 'HIGH'
    c.max_bounces = 24
    c.diffuse_bounces = 4
    c.glossy_bounces = 12
    c.transmission_bounces = 24
    c.transparent_max_bounces = 32
    c.volume_bounces = 2
    c.caustics_reflective = True
    c.caustics_refractive = True
    c.blur_glossy = 0.0
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.seed = seed
    c.use_guiding = guiding
    if guiding:
        c.use_surface_guiding = True
        c.use_volume_guiding = False
        c.guiding_training_samples = 128
    sc.cycles_curves.shape = 'THICK'
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = pct
    sc.render.film_transparent = False
    sc.render.filter_size = 1.2
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Base Contrast'
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '16'

def set_border(sc, x0, y0, x1, y1, crop=True):
    """Fractions of the frame, origin bottom-left (Blender convention)."""
    sc.render.use_border = True
    sc.render.use_crop_to_border = crop
    sc.render.border_min_x, sc.render.border_min_y = x0, y0
    sc.render.border_max_x, sc.render.border_max_y = x1, y1

def render(sc, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sc.render.filepath = path
    t = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t
    print(f"RENDERED {path} in {dt:.1f}s")
    return dt
