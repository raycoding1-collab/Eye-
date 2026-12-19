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

## Round 2 (`reviews/round2/`)
| Region | For | Against |
|---|---|---|
| Full frame | Living catchlight (archway) up-right of the pupil; natural fissure (round medial U, acute lateral); skin texture visible | Crypts read as an even ring of identical black lens holes (polka dots); meshwork too cellular; lower margin a smooth orange band |
| Nasal iris (100%) | Meshwork reads as tissue rather than hair | Cell net looks like crackle glaze; crypts black holes; bridge fibre curves read as straight needles |
| Tear line (100%) | Iris bottom and lid relationship correct | Margin waxy and lip-like; meibomian openings render as scattered white sugar dots; meniscus only a faint grey line |
| Upper margin (100%) | Lid margin falls off in focus believably (2 mm in front of the focal plane), wet pink edge | Radialised strands look like long neon rays |

Changes for round 3 (weakest first): meshwork radialised moderately (cells 0.22 x 1.1 mm and 0.08 x 0.5 mm),
broader softer strands with varied brightness, strand whitening reduced by a third; crypts cut to ~1/3, rounded,
crossed by fine strands, no pale halos (crest computed before crypts); needle bridges removed. Lid margin zoned
(wet mucosa 0.15 mm -> single irregular row of dark gland openings -> grey line -> anterior margin -> skin) using an
along-margin coordinate; archway widened so the meniscus catches a longer line.

## Round 3 (`reviews/round3/`)
| Region | For | Against |
|---|---|---|
| Full frame | Iris now reads as a real blue iris (fine wavy radial texture, pale pupillary zone, ragged collarette, few small crypts, dark limbal ring); natural upper catchlight; eye looks alive, not creepy | Upper margin a bare ~0.7 mm band under the lashes (rolled-tube lid); lateral fornix saturated red |
| Nasal iris (100%) | Fine pale trabecular net over deep blue in the caustic shadow reads as tissue; soft limbus; subtle vessels | Bright pupillary zone soft and finely streaked |
| Pupil (100%) | Ruff beading holds up; photographer's head nicks the catchlight corner | Catchlight a flat mid-grey slab, not a bright highlight; pupillary zone looks like brushed fur |
| Tear line (100%) | Single row of meibomian openings reads right | White sugar-like specks (skin pores under raking light); meniscus a dark line, not a wet bright line |
| Temporal (100%) | Sclera falls into believable macro defocus; faint vessels | Door-gap highlight on the sclera a perfectly smooth stripe |

Changes for round 4: steeper upper margin (lash line at the edge); fornix pale conjunctival pink; pores toned
down 3x and finer; gland openings smaller; sky part of the archway brighter, ground darker (bright catchlight with
modest fill); archway recentred (-8..25 deg azimuth) so the lower tear meniscus reflects it along the lid; pupillary
meshwork less radial, micro-noise isotropic; scleral tear-film relief 5x stronger to break the highlight.

## Round 4 (`reviews/round4/`) and blind test 1
Full frame: bright window catchlight with the photographer's silhouette over the pupil (eye reads alive, not
creepy); lash line at the lid edge; calmer canthus colours. Pupil crop: pupillary zone now fibrous rather than fur.

**Blind test 1** (fresh subagent, 6 shuffled metadata-free 512 px crops of iris/pupil, limbus, tear line; no code
or notes shown; key in `reviews/blind/blind1_key.json`): **all six judged CG, 75-85 % confidence.** Flaws named:
1. iris fibres an evenly bright, translucent, glowing web without self-shadowing; Voronoi-like crossings;
2. denoiser watercolour smear and no grain; 3. no crisp focal plane; 4. corneal reflection visible over the pupil
but not over the iris; 5. lid margin dry/waxy, scattered white bumps, flat lashes, meniscus too uniform;
6. ruff a regular ribbed coil; 7. sclera/limbus flat.

Denoising check (`round4/tearline_denoise_check.png`): the white bumps are present without denoising too, so they
are geometry (out-of-focus vellus hairs blurred into dots), not denoiser artefacts; 192 spp is very noisy before
denoising, which explains the smear.

Changes for round 5: iris SSS radius 90 -> 40 um (form shading instead of glow), relief +40 %, painted strand
whitening nearly halved; archway sky 2.5x brighter (catchlight reads over iris too); ruff beads irregular in spacing,
height and lip width; skin SSS smaller, more specular; meniscus width varies along the lid; glossier lashes;
vellus hairs cut by two-thirds and finer; pixel filter 1.2 -> 1.0; review crops at 384 spp and finished with grain
and halation so judges see final-look pixels.

## Direction change and anime-hyperreal rounds (`reviews/anime1..4/`)
See `docs/DIRECTION_CHANGE.md`. Physical glow pushed (no emission), idealised anatomy, smaller pupil, tighter framing,
saturated luminous palette, darker room, smaller brighter window (bright catchlight with low fill).

**Impact test 1** (fresh subagent, one look at `anime3/full_960.png`): remembered "a huge, wide-open eye with an
electric-blue iris ... staring straight at me"; details that stuck: the pale aqua ring around the pupil and the
square window highlight in the pupil. Felt: watched, uneasy. Hard to look away: 7/10. Off: temporal sclera like
porcelain/prosthetic; near-black nasal corner with a reddish lump; lashes painted/combed, lower lashes like stray
hairs; too saturated. Not just "a blue eye", so composition and light pass; realism items fixed for the final:
sclera specular removed (gloss only from the tear film) and SSS tightened; upper lid lowered ~0.5 mm (relaxed, not
staring); caruncle smaller and paler; lower lashes sparser and shorter; upper lashes less regular; finished with
AgX Medium High Contrast (less saturation) and a 0.6-stop darkroom burn on the temporal sclera.
Verification: `anime4/full_640_finished.png`.

## Final (`renders/final/`)
4K still `eye_4k.png` (16-bit) / `eye_4k.jpg`; film `eye_film.mp4` (7 s, 1920x1080, 24 fps). Rendered as 8 overlapping
strips (256 spp, adaptive 0.01, OIDN), 53-66 min each, with denoised key/fill light-group passes for the film.
100% inspection (`reviews/final_100_*.png`):
- Pupil/iris: crisp window catchlight with the viewer's silhouette; beaded irregular ruff; fibrous ice-blue pupillary
  zone, ragged collarette, glacier-like trabeculae over deep blue crevasses. Holds up.
- Inner canthus: dark, soft, quiet. Temporal: door-gap reflection bends correctly on the corneal limb; sclera vessels
  and broken wet highlight; warm lid reflected in the corneal edge.
- **Open flaw:** where lid skin is in the focal plane (lower lid, upper margin), the polygonal skin-furrow network is
  more regular and crisper than real skin ("crackle glaze"). Not visible at full-frame size. Fix prepared (softer,
  domain-warped, lower-contrast network); needs strips 1, 2, 6 and 7 re-rendered (~4 h).
Tests: blind test 1 judged all six crops CG (before the iris/skin/sclera rebuilds); impact test 1 scored 7/10
"hard to look away" and its realism notes were fixed before the final. A second blind test was not run: after the
change to an anime-hyperreal target, "passes as a photograph" is no longer the goal, so the brief's two-clean-passes
gate was not met and is not claimed.

## Skin re-render (v2, final)
The skin-furrow fix was proven at 100% before rendering: v2 (softer, warped network) still showed crackle, so v3
varies furrow depth so most polygon edges fade, as on real lid skin (`reviews/skinfix/crackle_v1_v2_v3.png`).
Strips 1, 2, 6, 7 (in-focus lid skin) re-rendered with v3; strips 0, 3, 4, 5 reused. 100% checks: upper margin
(`skinfix/upper_margin_v2_100pct.png`) and lower lid (`skinfix/final_v2_crackle_region.png`) show soft skin with faint
creases and no crackle; the three overlap bands between reused and re-rendered strips show no seams.
Outputs: `renders/final/eye_4k.png` / `.jpg`, `renders/final/eye_film.mp4`; previous versions kept as `*_v1`.
