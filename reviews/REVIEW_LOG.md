# Review log

Each round: full frame at 960 px plus 100% crops of the 4K frame (640x360 each, final-quality iris). Evidence for
and against, the weakest point, the single change made for it. Images in `reviews/roundN/`.

## Pre-rounds (step 4, interpretation A at 640-960 px)
- Round 2-4 of A: light hierarchy achieved (iris brightest, sclera and skin quiet), archway reflection designed.
- Against: skin and lid margins smooth plastic bands; lashes painted strokes; orange-red fornix; crypts in a regular
  dotted ring; pupillary zone a white starburst.

## Round 1 (`reviews/round1/`)
User feedback during this round: "does not look natural yet", "make sure it does not look creepy", "the pupil is
great but other parts look artificial".

| Region | For | Against |
|---|---|---|
| Full frame | Strong hierarchy; iris lit by its own caustic; vignette and grain read photographic | Doll-like symmetric almond with pointed canthi; uniform orange-brown margin band; flat matte sclera; void-like surround risks a creepy read |
| Pupil (100%) | Beaded ruff reads real; archway + photographer silhouette reads as a doorway with a figure | Pupillary zone looks like brushed metal (radial-blur look, banned); doorway is a perfectly uniform grey rectangle |
| Nasal iris (100%) | Soft limbus; caustic shadow on the nasal periphery | Ciliary zone reads as a hairbrush: parallel smooth fibre tubes; white fuzzy collarette; sclera dark green-grey |

Weakest point: the iris stroma (hero element) reads as hair. Three earlier rounds of tuning the ridge/fibre method
gave no clear gain, so per the brief the method was replaced:
- **Iris stroma rebuilt** as an anisotropic, domain-warped Voronoi trabecular meshwork in the height field (coarse
  + fine in the ciliary zone, finer and more radial in the pupillary zone). Crypts are now selected gaps of a
  mid-scale meshwork (rounded lens shapes bounded by strands). Fibre curves reduced to short bridges over crypts.
Also queued for round 2 (other regions, informed by research on what makes CG eyes look dead or creepy):
- Natural fissure: blunt rounded medial corner (caruncle U), acute lateral corner, upper lid peak just nasal of the
  pupil, lower lid lowest just temporal and meeting the limbus (no scleral show).
- Skin: polygonal furrow network stretched along the lid, sparse pores, crinkles, freckles, redness toward the
  margin, broken oily sheen; margin mucosa narrower and glossy with meibomian gland openings.
- Catchlight: the archway moved up and slightly temporal (~21 deg off axis) so it reflects as a natural upper
  catchlight overlapping the pupil edge; brighter (soft front fill ~1/3 of the key on forward-facing skin) so the
  face reads and the tear meniscus catches a line of light. Archway is now an emissive view (sky, horizon, dark
  verticals, frame) instead of a uniform rectangle. Tear-film unevenness restored (MNEE no longer used).
- Lashes: rooted at the margin edge, denser, more forward; lower lashes shorter and finer.
