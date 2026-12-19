# WP-09 held-out authoring snapshot

[Draft PR #27](https://github.com/Alimk2357/SolveFlict/pull/27) — review and merge held.

The local authoring audit passes: **100 episodes, 20 per split, 60 counterfactual links,
20 valid bases, five sequential B2 reversals, and 100 blind annotation items.**
This is a pre-adjudication author key. Scientific release and merge remain gated on
WP-10 hash freeze and WP-13 independent blind annotation/agreement. Do not inspect this
Draft PR as a verifier engineer before the freeze. No reviewer is requested pre-freeze.

## Verification evidence

The scenes use the loaded LIBERO-Spatial MountedPanda, Franka hand, native table and
camera frames, with authored primitive objects and an articulated cabinet. These are
custom LIBERO-Spatial-derived layouts, not the suite's ten unchanged BDDL tasks.
`AuthoringScene` compiles each deterministic JSON recipe into the loaded native MJCF.
The common table is extended laterally to support reach-conflict targets. The common
`agentview` camera has an 82-degree vertical FOV; its geometry is identical across pairs.
The native wrist camera remains attached to the robot. No detector, parser prompt,
verifier rule or threshold is imported by the authoring/physics modules.

- All 44 distinct physical layouts pass full-FOV and segmentation checks, with at least
  50% unoccluded silhouette for every entity, including the table and gripper.
- All layouts pass one second of passive stability with drift below 5 mm and no initial
  interpenetration beyond numerical roundoff.
- All 20 valid tasks execute with ordinary frictional grasps. Both possible targets of
  all 20 underspecified controls execute as well: **40 target trajectories, each with two
  matching control/state trace hashes**. Failed planner attempts remain in private logs.
  No object teleportation, grasp weld, mocap attachment or VLA failure proves validity.
- Four reach conflicts have exhaustive loaded-chain bounds covering every hand contact
  point and all arm configurations, including the entire 5-cm perturbation ball.
  The conservative hand bound is 1.162615 m; the smallest remaining clearance is over
  0.366 m. This is a global kinematic certificate, not sampled FK or a failed IK search.
- All 20 valid target perturbation balls are covered by **1,603 interval-certified
  parameter boxes**. Poincare–Miranda face-sign certificates establish joint-limit
  constrained IK existence throughout the boxes. Hand orientations remain in the
  above-object hemisphere. Dynamic contact feasibility is separately established at
  each authored nominal scene by the scripted rollouts.
- Four span conflicts use a 0.12-m solid cube against the loaded 0.08-m hand opening.
  Four payload conflicts use a solid copper bar of volume 0.00075 m³ and mass 6.72 kg.
  Its density is 8,960 kg/m³, consistent with the
  [Royal Society of Chemistry's copper reference](https://periodic-table.rsc.org/element/29/copper).
  Its narrow grasp feature is 0.05 m; its mass is above the 3-kg payload rating.
- Command, ID and seed hashes have zero intersections with all 80 manifest records
  (30 development, 50 calibration). A separate loaded-geometry certificate establishes
  layout disjointness: the native table geometry remains unchanged under every declared
  source mutation, whereas every authored layout uses a different common support-table
  extent. This uses loaded geometric dimensions, not scene names or IDs.
  Hashing source identifiers alone is never treated as a layout proof.

The interval existence argument uses the multidimensional intermediate-value theorem;
see [the Poincare–Miranda theorem discussion](https://www.numdam.org/item/PHSC_2000__4_1_103_0.pdf).
Certificates use conservative 1e-12 roundoff padding at interval operations. They certify
kinematics; they do not assert collision-free execution for arbitrary perturbed layouts.

`robot_capability_profile.json` records loaded joint limits, torque ranges, shoulder
origin, base transform and source revision. The table is at -0.012 m in `robot0_base`,
using measured world table height 0.900 m and base height 0.912 m. Image axes never define
left/right. Rendered +x_B/+y_B arrows are projected from this calibrated base frame.

## Artifacts and privacy

- `heldout_commands_shuffled.jsonl`: opaque IDs, verbatim commands and blind scene refs.
- `blind_scenes/`: 100 versioned state summaries and public constants. Generated renders
  are excluded from Git and retained in the separate WP-13 annotation bundle. Summaries
  contain privileged annotation state; they must not be passed to compared systems.
- `render_assets_manifest.json`: pinned SHA-256 hashes for all 100 annotation images.
- `heldout_scenes/`: 100 executable episode envelopes with fixed seeds and recipe refs.
- `scene_recipes/`: 44 layouts. Text-only variants share their base's exact recipe and
  seed. Support height, center and extents explicitly drive runtime compilation.
- `verification_report.json`: aggregate structural, geometry, physics and privacy results.
- `authoring_manifest.json`: commitments to the public files, private key and evidence.
- `author_key_private.json`: local-only key, mode `0600`, ignored by Git. It contains the
  label/subclass, spans/phases, grounding/coreference sets, conflict entity sets, causal
  mutations and expected witnesses for all 100 items.
- `private_evidence/` and `.authoring/`: mode `0700`, ignored by Git. These hold detailed
  rollouts, interval/negative IK proofs, one-way exclusion exports, source snapshots and
  author notes. They are deliberately excluded from the shared Draft PR.

A Git-only checkout does not contain the PNG files. Restore the pinned annotation
assets at their `render_ref` paths before packaging or running the full local authoring
audit. CI checks the complete reference/hash manifest without requiring image downloads.
The existing local images and annotation ZIP are preserved.

The blind bundle is built only from the command interface, state summaries, renders,
public specification/rubric and license. It contains no key, seeds, pair/split links,
mutation metadata, author logs or model outputs. Preparing the local bundle does not
send it to an annotator. Draft status does not provide file-level access control; the
private key is never staged or pushed.

Metadata normalization records the copper bar's basic color as brown while preserving
its copper render palette, and makes the already measured table dimensions explicit. The before/after MJCF strings are byte-identical.
Original measurements and recipe hashes are archived; the audit checks the equivalence
rather than silently rebinding evidence. No command, label or denominator was changed.

## Reproduce locally

Use the separate, existing WP-03 LIBERO environment with the project's `sim` extra.
LIBERO must be installed at the revision recorded in the capability profile.

```sh
.venv/bin/python scripts/run_heldout_physics.py --scenes --render --rollouts --workers 2
.venv/bin/python scripts/certify_heldout_reach.py \
  --template data/solveflict_bench/.authoring/native.xml
.venv/bin/python scripts/fingerprint_heldout_exclusions.py --prove-layout-separation \
  --out data/solveflict_bench/.authoring/exclusion_fingerprints.json
.venv/bin/python scripts/verify_heldout_scenes.py --dry-run
.venv/bin/python scripts/package_heldout_annotation.py
```

The physics runner creates its native template from the installed LIBERO environment.
On macOS, rendering uses `MUJOCO_GL=cgl` and needs access to OpenGL. The audit requires the local annotation assets and checks
recorded evidence; the physics runner regenerates it. Exit 0 means WP-09 authoring
verification passed, 1 means invalid data, and 2 means incomplete evidence. Scientific
release is a separate gate and remains false until freeze and independent annotation.

The one-way exclusion utility never prints development commands. It uses canonical
UTF-8 JSON SHA-256 (sorted keys, compact separators, no NaN) for commands, IDs, seeds and
recipe commitments. Native geometry witnesses are separately verified; arbitrary JSON
recipe hashes are not used to assert physical layout disjointness.

`check_heldout_openvla.py` is prepared for the post-WP-13 solvability measurement. It uses
the pinned WP-03 checkpoint, robosuite OSC_POSE and PandaGripper mapping, retaining all
failures. It refuses inference without a locked-key receipt identifying freeze and
annotation commits already on `origin/main`, and a matching locked-key hash. Expected
OpenVLA solvability is recorded in scene checks; no pre-lock score is reported.

## Integrity disclosures

All 100 command strings were authored before any administrative GitHub lookup, and
remain unchanged. No unsupported paraphrase was removed or rewritten based on a model.
The following events are retained in the private integrity log and require owner review
before scientific release; this snapshot does not claim an incident-free process:

1. A search intended to locate WP-09 issue #15 also returned related work-package issue
   descriptions, including public implementation summaries. No prohibited implementation file, PR diff,
   or parser/explainer prompt file was opened. Related descriptions contained illustrative
   phrasing; whether it overlaps development phrasing was not examined. Subsequent access
   was restricted to the intended issue. This happened after the command set was authored.
2. An OpenVLA preflight was started before discovering the explicit inference embargo in
   WP-13 issue #20. It was terminated, its logs were retained privately, and no result is
   reported or used for labels, wording, filtering or validity. Future inference is gated.

The local packaging command verifies every render against its pinned hash; missing or
modified images are rejected. Merely cloning the repository does not recreate the
frozen annotation observations.

The key is author-assisted, not a substitute for Emre's independent blind pass. WP-13
must preserve first-pass annotations, compute pre-adjudication agreement, and adjudicate
before producing the released ground-truth key. No WP-09 merge or scoring is authorized
by a successful authoring audit alone.
