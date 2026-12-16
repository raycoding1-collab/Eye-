"""Cornea + tear film (outer optical surface), posterior cornea, crystalline lens.
Outer surface = one surface of revolution: aspheric cornea blending through a limbal sulcus into a
tear film 20 um above the 12 mm sclera. Shader: refractive (IOR 1.376) over the cornea, thin wet film
(Fresnel gloss + straight transmission) over the conjunctiva."""
import bpy, math
import numpy as np
from ..lib.config import *
from ..lib.util import mesh_from_arrays, new_material, node, lnk, link

FILM_R = GLOBE_R + 0.02

def conic_y(r, R, Q, apex_y):
    r = np.asarray(r, float)
    return apex_y + r * r / (R * (1 + np.sqrt(np.clip(1 - (1 + Q) * r * r / (R * R), 0, None))))

def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

CORNEA_OUT_R = 6.45     # cornea object extends to here (over opaque limbal sclera); tear film beyond

def outer_profile(n_cornea=420, n_sclera=260, alpha_max_deg=108.0):
    """Returns (r, y) profile points (mm) from apex outward, and radial blend factor (0 cornea, 1 sclera)."""
    # Dense rings, finer near limbus
    s = np.linspace(0, 1, n_cornea)
    r1 = CORNEA_OUT_R * (0.55 * s + 0.45 * s ** 1.6)
    yc = conic_y(r1, CORNEA_R, CORNEA_Q, CORNEA_APEX_Y)
    ys = -np.sqrt(np.clip(FILM_R ** 2 - r1 ** 2, 0, None))
    w = smoothstep(LIMBUS_R - 0.35, LIMBUS_R + 0.45, r1)
    y1 = (1 - w) * yc + w * ys
    # continue on the film sphere by polar angle
    a0 = math.asin(CORNEA_OUT_R / FILM_R)
    a = np.linspace(a0, math.radians(alpha_max_deg), n_sclera)[1:]
    r2 = FILM_R * np.sin(a); y2 = -FILM_R * np.cos(a)
    return (r1, y1), (np.concatenate([[r1[-1]], r2]), np.concatenate([[y1[-1]], y2]))

def revolve(r, y, nt, cap=True):
    """Surface of revolution about Y. r,y in mm. Returns verts (m), faces, ring radii per vertex."""
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    start = 1 if (cap and r[0] == 0) else 0
    R = r[start:]; Y = y[start:]
    X = R[:, None] * np.cos(th)[None]; Z = R[:, None] * np.sin(th)[None]
    V = np.stack([X, np.broadcast_to(Y[:, None], X.shape), Z], -1).reshape(-1, 3)
    nv = len(R)
    I, J = np.meshgrid(np.arange(nv - 1), np.arange(nt), indexing='ij')
    q = np.stack([I * nt + J, I * nt + (J + 1) % nt, (I + 1) * nt + (J + 1) % nt, (I + 1) * nt + J], -1).reshape(-1, 4)
    faces = [q]
    verts = V
    if start == 1:
        c = len(V)
        verts = np.vstack([V, [[0, y[0], 0]]])
        tri = np.stack([np.full(nt, c), (np.arange(nt) + 1) % nt, np.arange(nt)], -1)
        faces = [q, np.concatenate([tri, tri[:, -1:]], 1)]  # degenerate quad -> stored as tri below
    return verts * MM, faces

def build_mesh(name, r, y, nt, outward=True):
    """Revolved mesh. With outward=True the geometric normal is (dy, -dr) in the profile plane, i.e. it points
    away from the eye centre for a profile running from the apex outward (Cycles uses Ng for entering/exiting)."""
    verts, faces = revolve(r, y, nt)
    q = faces[0]
    if outward:
        q = q[:, ::-1]
    if len(faces) > 1:
        tri = faces[1][:, :3]
        if outward:
            tri = tri[:, ::-1]
        ob = mesh_from_mixed(name, verts, q, tri)
    else:
        ob = mesh_from_arrays(name, verts, q)
    return ob

def mesh_from_mixed(name, verts, quads, tris):
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, np.float32)
    loops = np.concatenate([quads.ravel(), tris.ravel()]).astype(np.int32)
    starts = np.concatenate([np.arange(0, quads.size, 4), quads.size + np.arange(0, tris.size, 3)]).astype(np.int32)
    me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(len(loops)); me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(starts)); me.polygons.foreach_set("loop_start", starts)
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(starts), bool))
    me.validate(clean_customdata=False)
    return bpy.data.objects.new(name, me)

def analytic_normals(ob, r_prof, y_prof, nt, outward=True):
    """Set custom normals from the profile's 2D normals revolved (exact smooth normals)."""
    dr = np.gradient(r_prof); dy = np.gradient(y_prof)
    # tangent (dr, dy) in (r,y) plane; normal = (dy, -dr) or (-dy, dr); want pointing away from centre (outward)
    nr, ny = dy, -dr
    L = np.hypot(nr, ny); nr /= L; ny /= L
    # outward check at apex: normal should point -Y
    if ny[1] > 0: nr, ny = -nr, -ny
    if not outward: nr, ny = -nr, -ny
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    start = 1 if r_prof[0] == 0 else 0
    NR = nr[start:]; NY = ny[start:]
    N = np.stack([NR[:, None] * np.cos(th)[None], np.broadcast_to(NY[:, None], (len(NR), nt)),
                  NR[:, None] * np.sin(th)[None]], -1).reshape(-1, 3)
    if start == 1:
        N = np.vstack([N, [[0, ny[0], 0]]])
    me = ob.data
    me.normals_split_custom_set_from_vertices([tuple(v) for v in N.astype(float)])

def cornea_material():
    m, nt, out = new_material("cornea_tearfilm")
    geo = node(nt, 'ShaderNodeNewGeometry')
    # radial distance from optic axis (object space == world here), in mm
    sep = node(nt, 'ShaderNodeSeparateXYZ'); lnk(nt, geo.outputs['Position'], sep.inputs[0])
    mx = node(nt, 'ShaderNodeMath', _operation='MULTIPLY'); lnk(nt, sep.outputs['X'], mx.inputs[0]); mx.inputs[1].default_value = 1000
    mz = node(nt, 'ShaderNodeMath', _operation='MULTIPLY'); lnk(nt, sep.outputs['Z'], mz.inputs[0]); mz.inputs[1].default_value = 1000
    cx = node(nt, 'ShaderNodeCombineXYZ'); lnk(nt, mx.outputs[0], cx.inputs['X']); lnk(nt, mz.outputs[0], cx.inputs['Y'])
    ln = node(nt, 'ShaderNodeVectorMath', _operation='LENGTH'); lnk(nt, cx.outputs[0], ln.inputs[0])
    blend = node(nt, 'ShaderNodeMapRange', _interpolation_type='SMOOTHSTEP')
    lnk(nt, ln.outputs['Value'], blend.inputs['Value'])
    blend.inputs['From Min'].default_value = LIMBUS_R - 0.15
    blend.inputs['From Max'].default_value = LIMBUS_R + 0.35
    # very low-frequency tear-film unevenness on the cornea, conjunctival micro-folds on the sclera
    tc = node(nt, 'ShaderNodeTexCoord')
    n1 = node(nt, 'ShaderNodeTexNoise', Scale=260.0, Detail=3.0, Roughness=0.5)
    lnk(nt, tc.outputs['Object'], n1.inputs['Vector'])
    n2 = node(nt, 'ShaderNodeTexNoise', Scale=5200.0, Detail=6.0, Roughness=0.62, Distortion=0.3)
    lnk(nt, tc.outputs['Object'], n2.inputs['Vector'])
    s1 = node(nt, 'ShaderNodeMapRange', **{'To Min': 0.0008, 'To Max': 0.035})
    lnk(nt, blend.outputs[0], s1.inputs['Value'])
    hmix = node(nt, 'ShaderNodeMix', _data_type='FLOAT')
    lnk(nt, blend.outputs[0], hmix.inputs['Factor']); lnk(nt, n1.outputs['Factor'], hmix.inputs['A']); lnk(nt, n2.outputs['Factor'], hmix.inputs['B'])
    bump = node(nt, 'ShaderNodeBump', Distance=0.00002)
    lnk(nt, s1.outputs[0], bump.inputs['Strength']); lnk(nt, hmix.outputs['Result'], bump.inputs['Height'])
    glass = node(nt, 'ShaderNodeBsdfGlass', IOR=CORNEA_IOR, Roughness=0.0, _distribution='MULTI_GGX')
    glass.inputs['Color'].default_value = (1, 1, 1, 1)
    lnk(nt, bump.outputs[0], glass.inputs['Normal'])
    # thin film over conjunctiva: Fresnel(1.336) gloss over straight-through transparency
    fr = node(nt, 'ShaderNodeFresnel', IOR=AQUEOUS_IOR); lnk(nt, bump.outputs[0], fr.inputs['Normal'])
    gl = node(nt, 'ShaderNodeBsdfGlossy', Roughness=0.015, _distribution='MULTI_GGX'); lnk(nt, bump.outputs[0], gl.inputs['Normal'])
    tr = node(nt, 'ShaderNodeBsdfTransparent')
    film = node(nt, 'ShaderNodeMixShader'); lnk(nt, fr.outputs[0], film.inputs[0]); lnk(nt, tr.outputs[0], film.inputs[1]); lnk(nt, gl.outputs[0], film.inputs[2])
    mix = node(nt, 'ShaderNodeMixShader'); lnk(nt, blend.outputs[0], mix.inputs[0]); lnk(nt, glass.outputs[0], mix.inputs[1]); lnk(nt, film.outputs[0], mix.inputs[2])
    lnk(nt, mix.outputs[0], out.inputs['Surface'])
    return m

def cornea_glass_material():
    m, nt, out = new_material("cornea_glass")
    g = node(nt, 'ShaderNodeBsdfGlass', IOR=CORNEA_IOR, Roughness=0.0, _distribution='MULTI_GGX')
    lnk(nt, g.outputs[0], out.inputs['Surface'])
    return m

def tearfilm_material():
    """Thin tear film over conjunctiva: Fresnel(1.336) gloss over straight-through transparency.
    Micro-folds of the conjunctiva break the highlight (bump)."""
    m, nt, out = new_material("tearfilm_sclera")
    tc = node(nt, 'ShaderNodeTexCoord')
    n2 = node(nt, 'ShaderNodeTexNoise', Scale=5200.0, Detail=6.0, Roughness=0.62, Distortion=0.3)
    lnk(nt, tc.outputs['Object'], n2.inputs['Vector'])
    n3 = node(nt, 'ShaderNodeTexNoise', Scale=900.0, Detail=3.0, Roughness=0.5)
    lnk(nt, tc.outputs['Object'], n3.inputs['Vector'])
    hm = node(nt, 'ShaderNodeMath', _operation='MULTIPLY_ADD'); lnk(nt, n3.outputs['Factor'], hm.inputs[0]); hm.inputs[1].default_value = 2.0; lnk(nt, n2.outputs['Factor'], hm.inputs[2])
    bump = node(nt, 'ShaderNodeBump', Strength=0.25, Distance=0.00002)
    lnk(nt, hm.outputs[0], bump.inputs['Height'])
    fr = node(nt, 'ShaderNodeFresnel', IOR=AQUEOUS_IOR); lnk(nt, bump.outputs[0], fr.inputs['Normal'])
    gl = node(nt, 'ShaderNodeBsdfGlossy', Roughness=0.02, _distribution='MULTI_GGX'); lnk(nt, bump.outputs[0], gl.inputs['Normal'])
    tr = node(nt, 'ShaderNodeBsdfTransparent')
    film = node(nt, 'ShaderNodeMixShader'); lnk(nt, fr.outputs[0], film.inputs[0]); lnk(nt, tr.outputs[0], film.inputs[1]); lnk(nt, gl.outputs[0], film.inputs[2])
    lnk(nt, film.outputs[0], out.inputs['Surface'])
    return m

def refract_sheet_material(name, ior, shadow_transparent=False):
    m, nt, out = new_material(name)
    g = node(nt, 'ShaderNodeBsdfRefraction', IOR=ior, Roughness=0.0)
    if not shadow_transparent:
        lnk(nt, g.outputs[0], out.inputs['Surface']); return m
    lp = node(nt, 'ShaderNodeLightPath'); tr = node(nt, 'ShaderNodeBsdfTransparent')
    mx = node(nt, 'ShaderNodeMixShader'); lnk(nt, lp.outputs['Is Shadow Ray'], mx.inputs[0])
    lnk(nt, g.outputs[0], mx.inputs[1]); lnk(nt, tr.outputs[0], mx.inputs[2]); lnk(nt, mx.outputs[0], out.inputs['Surface'])
    return m

def tearfilm_unevenness(ob, amp_um=0.25, seed=11):
    """Real-geometry tear-film unevenness on the cornea (no bump: MNEE needs true normals).
    Low-frequency sum of random sinusoids displaced along the normal, amplitude ~0.25 um."""
    import mathutils
    rng = np.random.default_rng(seed)
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(float)
    nrm = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("normal", nrm); nrm = nrm.reshape(-1, 3)
    d = np.zeros(len(co))
    for k in range(24):
        kv = rng.normal(size=3); kv /= np.linalg.norm(kv); f = rng.uniform(330, 2000)  # cycles per metre (0.5-3 mm)
        d += np.sin(co @ kv * f * 2 * np.pi + rng.uniform(0, 6.28)) / np.sqrt(f / 250)
    d *= amp_um * 1e-6 / d.std()
    co += nrm * d[:, None] * -1.0
    me.vertices.foreach_set("co", co.astype(np.float32).ravel()); me.update()

def build(coll=None, nt=1024, mnee=False, posterior=True, lens=True, uneven=True):
    """Default (mnee=False): exact optics for brute-force path-traced caustics: anterior cornea IOR 1.376,
    posterior cornea 1.336/1.376, lens surfaces. mnee=True was the experiment setup (docs/STEP3_IRIS_CORNEA.md)."""
    objs = {}
    (r, y), (rf, yf) = outer_profile()
    ob = build_mesh("cornea", r, y, nt)
    if uneven:
        tearfilm_unevenness(ob, amp_um=0.35)       # smooth vertex normals follow the displaced film
    else:
        analytic_normals(ob, r, y, nt)
    ob.data.materials.append(cornea_glass_material())
    ob.cycles.is_caustics_caster = True
    link(ob, coll); objs['cornea'] = ob
    ob = build_mesh("tearfilm", rf, yf, nt)
    analytic_normals(ob, rf, yf, nt)
    ob.data.materials.append(tearfilm_material())
    link(ob, coll); objs['tearfilm'] = ob
    if posterior:
        rp = np.concatenate([[0], np.linspace(0.02, 5.3, 220)])
        yp = conic_y(rp, CORNEA_POST_R, -0.3, CORNEA_APEX_Y + CORNEA_THICK)
        ob = build_mesh("cornea_posterior", rp, yp, nt // 2)
        analytic_normals(ob, rp, yp, nt // 2)
        ob.data.materials.append(refract_sheet_material("cornea_posterior", AQUEOUS_IOR / CORNEA_IOR, shadow_transparent=mnee))
        ob.cycles.is_caustics_caster = not mnee
        link(ob, coll); objs['posterior'] = ob
    if lens:
        rl = np.concatenate([[0], np.linspace(0.02, 4.2, 120)])
        yl = conic_y(rl, 10.0, -1.0, -9.78)
        ob = build_mesh("lens_front", rl, yl, 512); analytic_normals(ob, rl, yl, 512)
        ob.data.materials.append(refract_sheet_material("lens_front", LENS_IOR / AQUEOUS_IOR)); link(ob, coll); objs['lens_front'] = ob
        yb = -5.75 - (rl * rl / (6.0 * (1 + np.sqrt(np.clip(1 - rl * rl / 36.0, 0, None)))))
        ob = build_mesh("lens_back", rl, yb, 512); analytic_normals(ob, rl, yb, 512)
        ob.data.materials.append(refract_sheet_material("lens_back", AQUEOUS_IOR / LENS_IOR)); link(ob, coll); objs['lens_back'] = ob
    return objs
