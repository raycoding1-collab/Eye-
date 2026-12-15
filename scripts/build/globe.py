"""Sclera shell (opaque, SSS) with limbal fade under the cornea, and the dark fundus cavity."""
import bpy, math
import numpy as np
from ..lib.config import *
from ..lib.util import new_material, node, lnk, link
from .cornea import revolve, mesh_from_mixed, build_mesh

HOLE_R = 5.25          # sclera tissue starts (fully transparent) here, under the corneal periphery

def sphere_cap_profile(R, r_start, alpha_max_deg, n):
    a0 = math.asin(r_start / R)
    a = np.linspace(a0, math.radians(alpha_max_deg), n)
    return R * np.sin(a), -R * np.cos(a)

def sclera_material_basic():
    m, nt, out = new_material("sclera_basic")
    p = node(nt, 'ShaderNodeBsdfPrincipled')
    p.inputs['Base Color'].default_value = (0.72, 0.64, 0.57, 1)
    p.inputs['Subsurface Weight'].default_value = 1.0
    p.inputs['Subsurface Radius'].default_value = (1.0, 0.55, 0.35)
    p.inputs['Subsurface Scale'].default_value = 0.0006
    p.inputs['Roughness'].default_value = 0.55
    p.inputs['Specular IOR Level'].default_value = 0.15   # gloss comes from the tear film above
    limbal_alpha(nt, p.outputs[0], out)
    return m

def limbal_alpha(nt, shader_out, out):
    """Wrap a shader with a radial alpha fade (transparent inside the cornea, opaque outside)."""
    geo = node(nt, 'ShaderNodeNewGeometry')
    sep = node(nt, 'ShaderNodeSeparateXYZ'); lnk(nt, geo.outputs['Position'], sep.inputs[0])
    mx = node(nt, 'ShaderNodeMath', _operation='MULTIPLY'); lnk(nt, sep.outputs['X'], mx.inputs[0]); mx.inputs[1].default_value = 1000
    mz = node(nt, 'ShaderNodeMath', _operation='MULTIPLY'); lnk(nt, sep.outputs['Z'], mz.inputs[0]); mz.inputs[1].default_value = 1000
    # sclera encroaches more at top and bottom: scale z so the fade ellipse is 11.7 x ~10.8
    mz2 = node(nt, 'ShaderNodeMath', _operation='MULTIPLY'); lnk(nt, mz.outputs[0], mz2.inputs[0]); mz2.inputs[1].default_value = 1.075
    cx = node(nt, 'ShaderNodeCombineXYZ'); lnk(nt, mx.outputs[0], cx.inputs['X']); lnk(nt, mz2.outputs[0], cx.inputs['Y'])
    ln = node(nt, 'ShaderNodeVectorMath', _operation='LENGTH'); lnk(nt, cx.outputs[0], ln.inputs[0])
    tc = node(nt, 'ShaderNodeTexCoord')
    nz = node(nt, 'ShaderNodeTexNoise', Scale=900.0, Detail=4.0, Roughness=0.6)
    lnk(nt, tc.outputs['Object'], nz.inputs['Vector'])
    jit = node(nt, 'ShaderNodeMapRange', **{'To Min': -0.18, 'To Max': 0.18}); lnk(nt, nz.outputs['Factor'], jit.inputs['Value'])
    add = node(nt, 'ShaderNodeMath', _operation='ADD'); lnk(nt, ln.outputs['Value'], add.inputs[0]); lnk(nt, jit.outputs[0], add.inputs[1])
    fade = node(nt, 'ShaderNodeMapRange', _interpolation_type='SMOOTHERSTEP')
    fade.inputs['From Min'].default_value = LIMBUS_R - 0.45
    fade.inputs['From Max'].default_value = LIMBUS_R + 0.35
    lnk(nt, add.outputs[0], fade.inputs['Value'])
    tr = node(nt, 'ShaderNodeBsdfTransparent')
    mix = node(nt, 'ShaderNodeMixShader'); lnk(nt, fade.outputs[0], mix.inputs[0]); lnk(nt, tr.outputs[0], mix.inputs[1]); lnk(nt, shader_out, mix.inputs[2])
    lnk(nt, mix.outputs[0], out.inputs['Surface'])
    return fade

def uvea_material():
    m, nt, out = new_material("uvea")
    d = node(nt, 'ShaderNodeBsdfDiffuse'); d.inputs['Color'].default_value = (0.012, 0.009, 0.008, 1)
    lnk(nt, d.outputs[0], out.inputs['Surface'])
    return m

def fundus_material():
    m, nt, out = new_material("fundus")
    d = node(nt, 'ShaderNodeBsdfDiffuse'); d.inputs['Color'].default_value = (0.045, 0.008, 0.005, 1)
    lnk(nt, d.outputs[0], out.inputs['Surface'])
    return m

def build(coll=None, sclera_mat=None, nt=1024):
    objs = {}
    # outer scleral surface (closed shell: outer + inner + rim) so random-walk SSS is well defined
    ro, yo = sphere_cap_profile(GLOBE_R, HOLE_R, 112, 380)
    ri, yi = sphere_cap_profile(GLOBE_R - 0.65, HOLE_R * (GLOBE_R - 0.65) / GLOBE_R, 112, 300)
    # rim joins inner edge to outer edge at the hole; and back rim at alpha_max
    r = np.concatenate([ri[::-1], ro]); y = np.concatenate([yi[::-1], yo])
    ob = build_mesh("sclera", r, y, nt)
    # close the back by connecting last outer ring to first inner ring is unnecessary: hidden region
    mat = sclera_mat or sclera_material_basic()
    ob.data.materials.append(mat)
    ob.cycles.is_caustics_receiver = True
    link(ob, coll); objs['sclera'] = ob
    # uvea (ciliary body / choroid): dark pigmented lining inside the sclera, from behind the limbus back.
    # Blocks light transmitted through the sclera from flooding the anterior chamber; seen through the thin
    # limbal sclera it gives the limbus its grey-blue tone.
    ru, yu = sphere_cap_profile(GLOBE_R - 0.68, 5.6, 150, 220)
    ob = build_mesh("uvea", ru, yu, nt // 2, outward=False)
    ob.data.materials.append(uvea_material()); link(ob, coll); objs['uvea'] = ob
    # fundus cavity behind iris/lens: sphere, normals inward, front opening removed
    rf, yf = sphere_cap_profile(GLOBE_R - 0.9, 7.2, 179.5, 200)
    ob = build_mesh("fundus", rf, yf, 256, outward=False)
    ob.data.materials.append(fundus_material())
    link(ob, coll); objs['fundus'] = ob
    return objs
