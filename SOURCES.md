# Sources and licences
| Item | Source | Licence | Used for |
|---|---|---|---|
| Blender 5.3.1 (`bpy` module) | https://pypi.org/project/bpy/ (Blender Foundation) | GPL-2.0-or-later | Modelling, rendering |

The iris, cornea, sclera, lids and lashes are procedural and built by the scripts in `scripts/`.
No third-party texture or scan is used so far.
| Iris, cornea, sclera vessels, skin, lids, lashes, environment | Procedural, `scripts/build/*.py` (seeded) | Own work | All scene content |

Searched for a CC0 human-skin scan (Poly Haven and ambientCG are not reachable from the build container; Hugging Face
mirrors of Poly Haven contain no skin; the one "Skin-Texture" dataset found has no stated licence). None used.
Reference photos: none (the brief's author chose not to provide any); see `docs/STEP2_OBSERVATIONS.md`.
