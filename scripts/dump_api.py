"""Dump the RNA API of the installed Blender build for the areas this project uses.
Writes plain-text references to docs/api/. Run: bvenv/bin/python scripts/dump_api.py"""
import bpy, os, sys
OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "api")
os.makedirs(OUT, exist_ok=True)

def dump_struct(rna, f, title=None):
    f.write(f"\n=== {title or rna.identifier} ({rna.identifier}) ===\n")
    if rna.description: f.write(f"  # {rna.description}\n")
    for p in rna.properties:
        if p.identifier == "rna_type": continue
        extra = ""
        if p.type == "ENUM":
            try: extra = " {" + ", ".join(i.identifier for i in p.enum_items) + "}"
            except Exception: pass
        elif p.type in ("FLOAT", "INT"):
            try: extra = f" default={p.default if p.array_length==0 else list(p.default_array)} range=[{p.hard_min},{p.hard_max}]"
            except Exception: pass
        elif p.type == "POINTER":
            extra = f" -> {p.fixed_type.identifier}"
        f.write(f"  {p.identifier}: {p.type}{extra}  -- {p.description}\n")

v = bpy.app.version_string
with open(os.path.join(OUT, "render_cycles.txt"), "w") as f:
    f.write(f"Blender {v} build {bpy.app.build_hash.decode()} {bpy.app.build_date.decode()}\n")
    sc = bpy.context.scene
    dump_struct(sc.cycles.bl_rna, f, "scene.cycles")
    dump_struct(sc.render.bl_rna, f, "scene.render")
    dump_struct(sc.view_settings.bl_rna, f, "scene.view_settings")
    dump_struct(sc.display_settings.bl_rna, f, "scene.display_settings")
    dump_struct(sc.view_layers[0].cycles.bl_rna, f, "view_layer.cycles")
    f.write("\nview_transform options: " + str([i.identifier for i in sc.view_settings.bl_rna.properties['view_transform'].enum_items]) + "\n")
    try:
        sc.view_settings.view_transform = 'AgX'
        f.write("AgX looks: " + str([i.identifier for i in sc.view_settings.bl_rna.properties['look'].enum_items]) + "\n")
    except Exception as e: f.write(f"AgX err {e}\n")

with open(os.path.join(OUT, "objects_lights_camera.txt"), "w") as f:
    cam = bpy.data.cameras.new("c"); dump_struct(cam.bl_rna, f, "Camera"); dump_struct(cam.dof.bl_rna, f, "CameraDOF")
    for t in ("POINT", "SPOT", "AREA", "SUN"):
        L = bpy.data.lights.new(t, t); dump_struct(L.bl_rna, f, f"Light[{t}]")
    dump_struct(L.cycles.bl_rna, f, "light.cycles")
    me = bpy.data.meshes.new("m"); ob = bpy.data.objects.new("o", me)
    dump_struct(ob.cycles.bl_rna, f, "object.cycles")
    dump_struct(ob.visible_camera.__class__.__name__ and ob.bl_rna, f, "Object") if False else None
    for pid in ("visible_camera","visible_shadow","visible_diffuse","visible_glossy","visible_transmission","visible_volume_scatter","is_shadow_catcher","is_holdout"):
        f.write(f"  Object.{pid} exists: {hasattr(ob, pid)}\n")
    w = bpy.data.worlds.new("w"); dump_struct(w.cycles.bl_rna, f, "world.cycles")
    mat = bpy.data.materials.new("x"); dump_struct(mat.cycles.bl_rna, f, "material.cycles")
    dump_struct(mat.bl_rna, f, "Material")

with open(os.path.join(OUT, "shader_nodes.txt"), "w") as f:
    mat = bpy.data.materials.new("n"); mat.use_nodes = True if hasattr(mat, "use_nodes") else None
    nt = mat.node_tree
    wanted = [n for n in dir(bpy.types) if n.startswith("ShaderNode")]
    for name in sorted(wanted):
        try: node = nt.nodes.new(name)
        except Exception as e: continue
        f.write(f"\n=== {name} ===\n")
        f.write("  inputs: " + ", ".join(f"{s.name}<{s.type}>" for s in node.inputs) + "\n")
        f.write("  outputs: " + ", ".join(f"{s.name}<{s.type}>" for s in node.outputs) + "\n")
        for p in node.bl_rna.properties:
            if p.identifier in [q.identifier for q in bpy.types.ShaderNode.bl_rna.properties]: continue
            if p.type == "ENUM":
                f.write(f"  .{p.identifier}: {{{', '.join(i.identifier for i in p.enum_items)}}}\n")
            else:
                f.write(f"  .{p.identifier}: {p.type}\n")

with open(os.path.join(OUT, "compositor_nodes.txt"), "w") as f:
    sc = bpy.context.scene
    try:
        tree = bpy.data.node_groups.new("comp", "CompositorNodeTree")
        f.write(f"compositor: node group CompositorNodeTree; scene attr compositing_node_group exists: {hasattr(sc,'compositing_node_group')}\n")
    except Exception as e:
        f.write(f"node group err {e}\n"); sc.use_nodes = True; tree = sc.node_tree
    for name in sorted(n for n in dir(bpy.types) if n.startswith("CompositorNode")):
        try: node = tree.nodes.new(name)
        except Exception: continue
        f.write(f"\n=== {name} ===\n")
        f.write("  inputs: " + ", ".join(f"{s.name}<{s.type}>" for s in node.inputs) + "\n")
        f.write("  outputs: " + ", ".join(f"{s.name}<{s.type}>" for s in node.outputs) + "\n")
        for p in node.bl_rna.properties:
            if p.identifier in [q.identifier for q in bpy.types.CompositorNode.bl_rna.properties]: continue
            if p.type == "ENUM":
                f.write(f"  .{p.identifier}: {{{', '.join(i.identifier for i in p.enum_items)}}}\n")
            else: f.write(f"  .{p.identifier}: {p.type}\n")

with open(os.path.join(OUT, "geometry_modifiers.txt"), "w") as f:
    ob = bpy.data.objects.new("o2", bpy.data.meshes.new("m2"))
    for t in ("SUBSURF","DISPLACE","SOLIDIFY","NODES","SHRINKWRAP","MULTIRES"):
        m = ob.modifiers.new(t, t); dump_struct(m.bl_rna, f, f"Modifier[{t}]")
    hs = bpy.data.hair_curves.new("h") if hasattr(bpy.data, "hair_curves") else None
    f.write(f"\nbpy.data.hair_curves: {hs is not None}\n")
    if hs: dump_struct(hs.bl_rna, f, "Curves")
    ps = bpy.data.particles.new("p"); dump_struct(ps.bl_rna, f, "ParticleSettings")
print("done", v)
