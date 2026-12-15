# Step 3: iris and cornea

## Optics and the caustic: method decision (with evidence)
Images: `reviews/step3_cornea/`.

Geometry (`scripts/build/cornea.py`): anterior cornea is a conic (R 7.8 mm, Q -0.12, sag 2.59 mm at r 5.85 mm,
IOR 1.376) blending through a limbal sulcus into a tear film 20 um above the 12 mm sclera. Posterior cornea R 6.5,
Q -0.3, 0.55 mm central thickness, relative IOR 1.336/1.376. Crystalline lens surfaces behind the pupil
(relative IORs 1.40/1.336 and 1.336/1.40) for faint Purkinje images. A dark uvea lines the sclera from behind the
limbus. Geometric normals point outward (Cycles uses them for entering/exiting); shading normals are analytic.

1. **Cycles shadow caustics (MNEE)** were tried first (`scripts/tests/test_mnee.py`).
   - With the full optics (anterior + posterior cornea), MNEE delivers no light to the iris with area, point or
     sun keys (01). Making the posterior surface transparent to shadow rays does not help.
   - Isolation (02): MNEE only works with a *single* pure-glass refractive surface; any second surface on the
     shadow path (even a shadow-transparent non-caster) or a mixed/bumped caster shader disables it; sub-micron
     geometric tear-film unevenness makes it ripple.
   - Against ground truth (03, 04) MNEE is wrong even in its working configuration: at a 52 deg key it lights a
     partial crescent while brute force lights the whole iris; at an 80 deg grazing key it is blotchy.
2. **Ground truth**: brute-force path tracing with path guiding (CPU), no MNEE. An independent numpy ray trace
   through the same corneal surface (`scripts/analysis/caustic_angle.py`) predicts:
   - at 50-60 deg the iris is lit broadly (cornea focal length ~29 mm, iris only 3 mm behind it: little focusing);
   - at 75-85 deg (grazing, from the temporal side) the refracted beam is thrown across the anterior chamber: a
     bright caustic edge forms 2-3.5 mm nasal of centre (up to 1.5x the rest of the lit iris), the nasal periphery
     beyond it is in shadow and the temporal edge is in the limbal shadow. Relative to a surface facing the camera
     under the same light, the iris caustic is up to ~7x brighter: the physical reason an eye seems to make light.
   The path-traced renders agree with this prediction at both angles.

**Decision:** the inner glow is produced by brute-force refractive caustics with path guiding, through the exact
two-surface cornea. The key must have real angular size (a lit opening, not a 0.5 deg sun disc) for this to
converge; that also suits a motivated source. No emission anywhere on the eye.

Geometry fix found while checking clearances: with the pupil margin 3.0 mm behind the apex, the iris periphery would
pierce the posterior cornea. The pupil margin now sits 3.25 mm behind the apex ("about 3 mm"), giving a realistic
2.7 mm anterior chamber, and the iris periphery dives behind the limbus into the angle.
