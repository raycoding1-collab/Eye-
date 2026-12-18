"""Anatomical and photographic constants. Lengths in millimetres; MM converts to Blender units (metres).
World frame: eye centre at origin, gaze along -Y (toward camera), +Z up, +X = viewer's right.
Subject's LEFT eye: nasal side = viewer's left (-X), temporal = viewer's right (+X)."""
import math
MM = 1e-3

# Globe
GLOBE_R = 12.0                 # scleral radius
LIMBUS_R = 5.85                # corneal border radius (11.7 mm wide)
LIMBUS_Y = -math.sqrt(GLOBE_R**2 - LIMBUS_R**2)   # -10.478

# Cornea: aspheric (conic) anterior surface
CORNEA_R = 7.8
CORNEA_Q = -0.12               # mild prolate asphericity -> sag ~2.59 mm at r = 5.85
CORNEA_IOR = 1.376
CORNEA_THICK = 0.55
CORNEA_POST_R = 6.5
AQUEOUS_IOR = 1.336
LENS_IOR = 1.40

def conic_sag(r, R=CORNEA_R, Q=CORNEA_Q):
    return r * r / (R * (1 + math.sqrt(max(0.0, 1 - (1 + Q) * r * r / (R * R)))))

CORNEA_SAG = conic_sag(LIMBUS_R)              # ~2.59
CORNEA_APEX_Y = LIMBUS_Y - CORNEA_SAG          # ~-13.07

# Iris (in the plane normal to Y). Heights are measured toward the camera from IRIS_REF_Y.
# Pupil margin sits 3.25 mm behind the corneal apex (anterior chamber 2.7 mm from the endothelium);
# the periphery dives behind the limbus into the angle so it clears the posterior cornea.
IRIS_ROOT_R = 6.0
IRIS_REF_Y = -9.45
IRIS_ROOT_Y = IRIS_REF_Y       # alias used by older tests
PUPIL_R = 1.52                 # 3.04 mm pupil (constricted by the strong key; lets the iris dominate)
PUPIL_CENTER = (-0.24, -0.13)  # mm (x, z): nasal (-X) and inferior
PUPIL_ELLIPSE = 0.035          # fractional ellipticity
PUPIL_ELLIPSE_ANGLE = 0.6      # rad

# Camera: 100 mm macro at ~1:1, modelled by its entrance pupil distance and field of view.
CAM_DIST = 190.0               # entrance pupil to iris, mm
FIELD_W = 28.0                 # mm across the frame (16:9 -> 15.75 mm tall; iris dominates the height)
SENSOR_W = 36.0
FSTOP_NOMINAL = 8.0
MAGNIFICATION = SENSOR_W / FIELD_W   # 1.125

# Focus: the cornea images the iris to a virtual image ~2.71 mm behind the apex (paraxial trace through both
# corneal surfaces from an iris 3.25 mm behind the apex, magnification ~1.14). A macro lens focuses on that
# virtual image, not on the physical iris.
FOCUS_Y = CORNEA_APEX_Y + 2.71
