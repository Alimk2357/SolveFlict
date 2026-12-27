# WP-09 held-out authoring snapshot

[Draft PR #27](https://github.com/Alimk2357/SolveFlict/pull/27) — review and merge held.

The authoring audit passes: **100 episodes, 20 per split, 60 counterfactual links,
20 valid bases, five sequential B2 reversals, and 100 blind annotation items.**
This is a pre-adjudication author key. Scientific release stays gated on WP-13 independent
blind annotation and agreement. The WP-10 freeze (`1.0.0-m3-frozen`) is on `main`, and no
frozen file is changed here.

This is the second version of the snapshot. The first used primitive blocks, trays and an
82-degree camera. Review of PR #27 asked for native LIBERO-Spatial scenes and the WP-03
observation contract, so every scene, command, item ID and seed was replaced.

## Scenes

Each JSON recipe is turned into a BDDL problem and loaded by LIBERO itself through the WP-03
`LiberoSpatialEnv`. The table, MountedPanda, `agentview` camera, textures and OSC_POSE
controller are therefore the native ones. These are new layouts of native objects, not the
suite's ten unchanged tasks.

| Role | Asset |
|---|---|
| Task objects | `akita_black_bowl`, `glazed_rim_porcelain_ramekin` |
| Destinations and anchors | `plate`, `cookies` (red cookie box), `flat_stove`, `wooden_cabinet` and its top drawer |
| Span conflicts | wide wooden block, 0.12 m on every side, 650 kg/m³ |
| Payload conflicts | cast iron block, 0.15 × 0.06 × 0.10 m, 7200 kg/m³, 6.48 kg |

The two solid blocks are the only assets that LIBERO lacks. Drawer tasks move the ramekin
rather than the bowl, because the native drawer leaves the 3-cm clearance of Spec §4.8 only
for the ramekin. A wrong-attribute scene repaints the cookie box in one flat basic colour.

## Observation contract

| Stream | Image | Vertical FOV | Depth |
|---|---|---|---|
| Policy | 256 × 256 RGB-D | 45° (native) | metric, finite |
| Gate | 384 × 384 RGB-D | 70° | metric, finite |

Both streams share the native camera position. They come from `HeldoutSpatialEnv`, a subclass
of the WP-03 adapter that only replaces the layout reset. `check_heldout_openvla.py` runs in
the same class. The audit checks the shapes, the FOV, the camera position and the depth of
all 44 layouts.

Every task entity, including the reach-conflict targets, lies fully inside the 70° gate view
with at least 50% of its silhouette unoccluded. The table and the arm-mounted gripper leave
the native frame by design, so they carry the occlusion check but not the full-FOV check.
The narrower 45° policy view does not contain every object: reach-conflict targets, solid
blocks and objects on the cabinet can be cut by its border.

## Verification evidence

- All 44 layouts pass one second of passive stability with drift below 5 mm, and none has an
  initial interpenetration above 0.1 mm.
- Both candidate targets of all 20 bases execute through the 7-D policy action interface with
  frictional rim grasps: **40 target trajectories, each with two matching control/state trace
  hashes**. No teleportation, weld or mocap aid is used. Success is read from LIBERO's own
  `On` and `In` predicates, or from the Spec §4 lateral margin for table goals.
- Four reach conflicts have a certificate over all joint configurations. The arm cannot place
  its grasp point farther than 0.9561 m from the shoulder. The smallest clearance left
  after the 5-cm perturbation ball is 42 mm.
- All 20 valid target perturbation balls are covered by **12,279 interval-certified
  parameter boxes**. Poincare–Miranda face-sign certificates establish joint-limit
  constrained IK existence throughout the boxes.
- Commands, IDs and seeds have zero intersections with the 80 manifest records (30
  development, 50 calibration). Layouts are disjoint by geometry: each held-out plate is
  absent or at least 3 cm outside every region from which LIBERO samples the plate of a source
  task, and no source mutation moves or removes the plate.

The interval existence argument uses the multidimensional intermediate-value theorem;
see [the Poincare–Miranda theorem discussion](https://www.numdam.org/item/PHSC_2000__4_1_103_0.pdf).
Certificates use conservative 1e-12 roundoff padding at interval operations. They certify
kinematics; they do not assert collision-free execution for arbitrary perturbed layouts.

`robot_capability_profile.json` records loaded joint limits, torque ranges, shoulder origin,
base transform, camera geometry and source revision. The table is at -0.012 m in
`robot0_base`. Image axes never define left/right. The rendered +x_B/+y_B arrows are projected
from the calibrated base frame.

## Artifacts and privacy

- `heldout_commands_shuffled.jsonl`: opaque IDs, verbatim commands and blind scene refs.
- `blind_scenes/`: 100 state summaries, public constants and, in `renders/`, the 100
  annotation images (768 × 768, 70° gate view). Summaries contain privileged annotation
  state; they must not be passed to compared systems.
- `render_assets_manifest.json`: SHA-256 hashes of the 100 images. CI checks them.
- `heldout_scenes/`: 100 executable episode envelopes with fixed seeds and recipe refs.
- `scene_recipes/`: 44 layouts. Text-only variants share their base's exact recipe and seed.
- `verification_report.json`: aggregate structural, geometry, physics and privacy results.
- `authoring_manifest.json`: commitments to the public files, private key and evidence.
- `author_key_private.json`: local-only key, mode `0600`, ignored by Git.
- `private_evidence/` and `.authoring/`: ignored by Git. They hold rollouts, reach proofs, the
  one-way exclusion export and the packaged blind bundle.

The labels are not in this repository, but `heldout_scenes/` and `scene_recipes/` show which
items share a layout. Annotators must work from the blind bundle, not from a checkout. The
bundle holds only the command interface, state summaries, renders, public specification and
rubric, and license.

## Reproduce locally

Use the WP-03 LIBERO environment with the project's `sim` extra. LIBERO must be installed at
the revision recorded in the capability profile. The commands need the private key.

```sh
python scripts/run_heldout_physics.py --scenes --render --rollouts --workers 4
python scripts/certify_heldout_reach.py --workers 4
python scripts/fingerprint_heldout_exclusions.py --prove-layout-separation \
  --out data/solveflict_bench/.authoring/exclusion_fingerprints.json
python scripts/verify_heldout_scenes.py --dry-run
python scripts/package_heldout_annotation.py
```

On macOS, rendering uses `MUJOCO_GL=cgl`. Exit 0 of the audit means that WP-09 authoring
verification passed, 1 means invalid data, and 2 means incomplete evidence. Scientific
release is a separate gate and remains false until independent annotation.

`check_heldout_openvla.py` is prepared for the post-WP-13 solvability measurement. It refuses
inference without a locked-key receipt that identifies freeze and annotation commits already
on `origin/main`, and a matching locked-key hash. No pre-lock score is reported.

## Integrity disclosures

Items 1 and 2 concern the first version of the snapshot and are kept unchanged. "The command
set" in item 1 is that version's set. This snapshot does not claim an incident-free process.

1. A search intended to locate WP-09 issue #15 also returned related work-package issue
   descriptions, including public implementation summaries. No prohibited implementation file, PR diff,
   or parser/explainer prompt file was opened. Related descriptions contained illustrative
   phrasing; whether it overlaps development phrasing was not examined. Subsequent access
   was restricted to the intended issue. This happened after the command set was authored.
2. An OpenVLA preflight was started before discovering the explicit inference embargo in
   WP-13 issue #20. It was terminated, its logs were retained privately, and no result is
   reported or used for labels, wording, filtering or validity. Future inference is gated.
3. The second version was authored with an AI coding assistant after the
   freeze. Commands and scenes were written
   without opening the text of `D_val`/`D_cal` instructions, prompts, or the code of the
   parser, explainer, branches or arbiter. For the disjointness proof the assistant read field
   and mutation-key names, mutated entity names and seeds of the development manifest. The
   private key and evidence were produced in that session, so its transcript contains item
   labels. Verifier engineers must not open the transcript or the key before WP-13. The owner
   must record who had access to it and decide whether the WP-09 separation still holds.

The key is author-assisted, not a substitute for Emre's independent blind pass. WP-13
must preserve first-pass annotations, compute pre-adjudication agreement, and adjudicate
before producing the released ground-truth key. No WP-09 merge or scoring is authorized
by a successful authoring audit alone.
