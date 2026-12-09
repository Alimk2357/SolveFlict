# WP-05: Grounded 3D Scene Graph (OWLv2 + Depth) & SolveFlict-Text Adapter

| Field | Value |
|---|---|
| **WP ID** | `WP-05` |
| **GitHub Issue Title** | `feat(perception): implement OWLv2+depth 3D scene graph builder and SolveFlict-Text adapter` |
| **Issue Type** | `Feature` |
| **Suggested Branch** | `feat/wp05-scene-graph-perception` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Emre Aydoğmuş |
| **Phase / Milestone** | Phase 2 — `M2` (Subsystem Build) |
| **Deadline** | **2026-12-15** |
| **Blocked By** | `WP-04` |
| **Blocks** | `WP-08` |
| **Labels** | `core`, `enhancement`, `firewall` |

---

## 1. Objective & Scientific Context

Implement the perception half of Stage 1 (**Single-Pass Grounded Decomposition**, Section IV-A of [`docs/proposal/proposal.tex`](../../docs/proposal/proposal.tex)): constructing a 3D scene graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ from RGB-D observations via open-vocabulary OWLv2 + depth back-projection in LIBERO mode, and providing the matching `SolveFlict-Text` inventory adapter ($\mathcal{G}_{\text{txt}}$) for SaGC text mode without RGB-D or URDFs.

---

## 2. Scope

### In Scope
- `src/solveflict/perception/scene_graph.py`:
  - Runs open-vocabulary **OWLv2** detection (pinned HF checkpoint) on initial RGB observation $s_0$, back-projecting 2D detections using depth map + camera intrinsics/extrinsics into robot-base 3D coordinates (adapted from VeriGraph).
  - Applies eroded-mask median/percentile depth estimation to prevent boundary depth bleed, tracks occluded workspace bounds and detector confidence scores (`[tau_low, tau_high]` metadata), extracts attributes & articulation states (`open`/`closed`), and computes pairwise 3D metric relations (`left_of`, `right_of`, `inside`, `on_top_of`).
- `src/solveflict/perception/text_adapter.py`:
  - `SolveFlict-Text` builder converting SaGC JSON records (`floorplan`, `objects`, `people`) directly into $\mathcal{G}_{\text{txt}}$ (`SceneGraph` with `mode="text"`, RGB-D/3D metric attributes disabled).
- `tests/test_perception.py`: CPU unit tests with synthetic depth arrays & known camera projection matrices verifying accurate robot-base 3D back-projection, left/right sign convention consistency (`specs/task_specification.md`), occlusion flags, and SaGC text-inventory parsing into $\mathcal{G}_{\text{txt}}$.

### Out of Scope
- Premise parsing (`WP-06`), decision logic/margins (`WP-08`), and confidence threshold tuning (`WP-10`).

---

## 3. Technical Specifications & Deliverables

1. **Single-Pass Latency Design:** Extract scene detections for all candidate benchmark object queries in a single batched OWLv2 forward pass per episode at $t = 0$.
2. **Coordinate Frame Exactness:** Transform camera-frame back-projected 3D points cleanly into the exact robot-base frame defined in `specs/task_specification.md` so Branch B signed margins $m_k$ are consistent across camera angles (`agentview` vs. `robot0_base`).
3. **Uncertainty Metadata Preservation:** Never threshold away uncertain detections inside `scene_graph.py`; retain raw detector confidence scores and visible valid pixel counts $N_{\text{vis}}$ on every `SceneObject` node so Branch B (`WP-08`) can separate sensor misses (`PERCEPTION_UNCERTAIN`) from true scene contradictions.

---

## 4. Anti-Leakage & Scientific Integrity Rules

- Validate back-projection and OWLv2 label vocabulary strictly on `WP-04` $\mathcal{D}_{\text{val}}$ layouts only; never inspect held-out `WP-09` scenes.
- Keep `Kerem Kayabaş` off PR review prior to `WP-10` freeze.

---

## 5. Definition of Done & Verification Checklist

- [ ] `src/solveflict/perception/{scene_graph,text_adapter}.py` and `tests/test_perception.py` implemented.
- [ ] Run `pytest tests/test_perception.py -v` (CPU synthetic projection + SaGC text fixtures) $\rightarrow$ verifies <1 cm synthetic back-projection error, correct signed lateral sign, occlusion flag preservation, and valid `SceneGraph` schema output.
- [ ] Optional local GPU check on 5 $\mathcal{D}_{\text{val}}$ LIBERO images verifying OWLv2 inference latency and box plausibility.
- [ ] `ruff check` and GitHub CI green; PR reviewed by Emre Aydoğmuş.
