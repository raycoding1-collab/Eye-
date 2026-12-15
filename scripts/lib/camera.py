"""Camera that reproduces a 100 mm macro lens at ~1:1 on full frame (36 mm wide sensor, 16:9 crop)."""
import bpy, math
from mathutils import Vector
from .config import *
from .util import link, look_at

def macro_camera(target_mm, view_dir=(0, -1, 0), dist=CAM_DIST, field_w=FIELD_W, fstop=FSTOP_NOMINAL,
                 focus_mm=None, name="macro_cam", shift=(0.0, 0.0)):
    """target_mm: point the optical axis passes through (mm). view_dir: direction from target to camera.
    Focal length is the pinhole equivalent giving field_w at dist; aperture matches the object-side NA of
    a real lens at nominal f-number `fstop` and magnification SENSOR_W/field_w (pupil magnification 1)."""
    cd = bpy.data.cameras.new(name)
    cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = SENSOR_W
    cd.lens = SENSOR_W * dist / field_w
    cd.clip_start = 0.01; cd.clip_end = 100.0
    cd.shift_x, cd.shift_y = shift
    cam = bpy.data.objects.new(name, cd); link(cam)
    t = Vector(target_mm) * MM
    d = Vector(view_dir).normalized()
    cam.location = t + d * dist * MM
    look_at(cam, t)
    m = SENSOR_W / field_w
    A = dist * m / (fstop * (1 + m))          # entrance pupil diameter, mm
    cd.dof.use_dof = True
    fpt = Vector(focus_mm) * MM if focus_mm is not None else t
    cd.dof.focus_distance = (cam.location - fpt).dot(-d) if focus_mm is not None else dist * MM
    cd.dof.aperture_fstop = cd.lens / A
    cd.dof.aperture_blades = 9
    cd.dof.aperture_rotation = math.radians(11)
    cd.dof.aperture_ratio = 1.0
    bpy.context.scene.camera = cam
    return cam
