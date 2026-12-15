"""Step-1 benchmark: a representative mini eye scene (real-world metres) to time Cycles on this machine.
Usage: bvenv/bin/python scripts/bench/bench_render.py WIDTH HEIGHT SAMPLES OUT.png"""
import bpy, bmesh, math, sys, time, random
from mathutils import Vector
W, H, S, OUT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
random.seed(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'; c = sc.cycles
c.device = 'CPU'; c.samples = S; c.use_adaptive_sampling = True; c.adaptive_threshold = 0.01
c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'
c.max_bounces = 16; c.transmission_bounces = 16; c.glossy_bounces = 8; c.diffuse_bounces = 4
c.caustics_refractive = True; c.caustics_reflective = True; c.blur_glossy = 0.0
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.view_settings.view_transform = 'AgX'
sc.render.filepath = OUT; sc.render.image_settings.file_format = 'PNG'

def mat(name, base, rough=0.5, sss=0.0, trans=0.0, ior=1.45):
    m = bpy.data.materials.new(name); nt = m.node_tree; p = nt.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*base, 1); p.inputs['Roughness'].default_value = rough
    p.inputs['Subsurface Weight'].default_value = sss; p.inputs['Transmission Weight'].default_value = trans
    p.inputs['IOR'].default_value = ior
    if sss: p.inputs['Subsurface Radius'].default_value = (1.0, 0.4, 0.25); p.inputs['Subsurface Scale'].default_value = 0.0008
    return m

# eyeball (sclera) r = 12 mm
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.012, segments=256, ring_count=128)
eye = bpy.context.object; eye.data.materials.append(mat("sclera", (0.8, 0.74, 0.68), 0.35, sss=1.0)); bpy.ops.object.shade_smooth()
bm = bmesh.new(); bm.from_mesh(eye.data)
bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > 0.01048], context='VERTS'); bm.to_mesh(eye.data); bm.free()
# iris: displaced disc 6 mm radius, sitting ~3 mm behind corneal apex
bpy.ops.mesh.primitive_circle_add(vertices=256, radius=0.006, fill_type='TRIFAN', location=(0, 0, 0.0101))
iris = bpy.context.object
sub = iris.modifiers.new("sub", 'SUBSURF'); sub.levels = 6; sub.render_levels = 6; sub.subdivision_type = 'SIMPLE'
tex = bpy.data.textures.new("fib", 'STUCCI'); tex.noise_scale = 0.00025
dis = iris.modifiers.new("dis", 'DISPLACE'); dis.texture = tex; dis.strength = 0.00015; dis.texture_coords = 'LOCAL'
iris.data.materials.append(mat("iris", (0.25, 0.45, 0.75), 0.5))
iris.cycles.is_caustics_receiver = True
# cornea cap r = 7.8 mm, glass IOR 1.376
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0078, segments=128, ring_count=64, location=(0, 0, 0.01312 - 0.0078))
cor = bpy.context.object; bpy.ops.object.shade_smooth()
bm = bmesh.new(); bm.from_mesh(cor.data)
bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z + cor.location.z < 0.01046], context='VERTS'); bm.to_mesh(cor.data); bm.free()
cor.data.materials.append(mat("cornea", (1, 1, 1), 0.0, trans=1.0, ior=1.376))
cor.cycles.is_caustics_caster = True
# key light + dim environment
bpy.ops.object.light_add(type='AREA', location=(0.15, 0.12, 0.25)); key = bpy.context.object
key.data.energy = 40; key.data.size = 0.04; key.data.cycles.is_caustics_light = True
key.rotation_euler = (Vector((0, 0, 0.01)) - key.location).to_track_quat('-Z', 'Y').to_euler()
w = bpy.data.worlds.new("w"); sc.world = w; w.node_tree.nodes['Background'].inputs[1].default_value = 0.02
w.cycles.is_caustics_light = True
# camera: 100 mm on full frame, ~1:1, f/8
# 100 mm macro at ~1:1: entrance pupil ~190 mm from subject; field 32x18 mm -> pinhole-equivalent focal length
D = 0.19; cd = bpy.data.cameras.new("cam"); cd.sensor_width = 36; cd.sensor_fit = 'HORIZONTAL'; cd.lens = 36 * D / 0.032
cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
tgt = Vector((0, 0, 0.0101)); cam.location = tgt + Vector((0.25, -0.35, 1.0)).normalized() * D
cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
# object-side NA of f/8 at 1:1 (pupil magnification 1): A/D = 1/(N(1+m)) = 1/16 -> Blender fstop = lens / A
cd.dof.use_dof = True; cd.dof.focus_distance = D; cd.dof.aperture_fstop = cd.lens / (D * 1000 / 16)
t0 = time.time(); bpy.ops.render.render(write_still=True); t1 = time.time()
print(f"BENCH {W}x{H} samples={S} time={t1-t0:.1f}s")
