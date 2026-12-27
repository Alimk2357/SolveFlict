# SolveFlict: A Pre-Execution Detection and Feedback Mechanism for Premise Conflicts in VLAs

[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)
[![Paper & Docs License: CC BY 4.0](https://img.shields.io/badge/Paper%20%26%20Docs-CC%20BY%204.0-lightgrey.svg)](LICENSE-CC-BY-4.0.md)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![Implementation Freeze: 2026-12-27](https://img.shields.io/badge/Freeze%20Deadline-Dec%2027%2C%202026-orange.svg)](work_plan/README.md)

Official research repository for **SolveFlict** (Istanbul Technical University), building on **CLARA** (Park et al., *IEEE RA-L*, 2024) to detect and causally explain premise conflicts before a Vision-Language-Action (VLA) policy dispatches its first motor command.

> **Authoritative Proposal:** [`docs/proposal/proposal.tex`](docs/proposal/proposal.tex) | **Master Work Plan:** [`work_plan/README.md`](work_plan/README.md) | **Contributor Guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md)

---

## Problem & Conflict Taxonomy

Standard VLAs (`OpenVLA`, $\pi_0$, `RT-2`) are trained on valid imitation rollouts and exhibit **blind compliance**: when given contradictory, ungrounded, or physically impossible commands, they immediately emit continuous motor commands instead of refusing before motion begins. SolveFlict intercepts dispatch at $t = 0$ ($\mathbf{a}_0 = \mathbf{0}$ on conflict), enforces calibrated valid-task false-refusal control ($\alpha \in \{0.05, 0.10\}$), and generates witness-grounded causal explanations across three premise-conflict categories:

1. **Internal Conflict (`Branch A`):** Mutually exclusive logical, spatial, state/precondition, or count constraints within a single prompt across overlapping temporal scopes (e.g., *"Pick up the black cup and throw it on the floor without picking it up"*).
2. **Environment State Conflict (`Branch B`):** Entities, attributes, articulation states, or 3D base-frame spatial relations contradicting the observed scene (e.g., asking for *"the black bowl right of the box"* when all bowls sit to the left), cleanly separated from detector/occlusion uncertainty (`PERCEPTION_UNCERTAIN`).
3. **Physical Applicability Conflict (`Branch C`):** Tasks violating universal physical laws (mid-air suspension, interpenetration, impossible speeds) or embodiment URDF/MJCF limits (workspace reach, gripper span, rated payload torque, kinematic IK).

---

## Architecture Overview

```mermaid
flowchart LR
    INP["Inputs at t=0: RGB-D s0 + Prompt x_g + Robot URDF"]
    SG["MM-Grounding-DINO-Large + Depth -> 3D Scene Graph G"]
    PF["Outlines Qwen3.5-4B -> Premise Frame P"]
    BA["Branch A Internal: Logic Axioms + DeBERTaV3 NLI"]
    BB["Branch B Env State: 3D Metric Rules + Uncertainty Band"]
    BC["Branch C Physical: Physics Laws + URDF/IK Limits"]
    ARB["Split Conformal Arbiter: S = max_b s_b <= q_hat"]
    OK["Valid: Dispatch to OpenVLA-7B"]
    BLK["Conflict / Unsure: Block a0=0 -> Witness Qwen3.5-4B"]

    INP --> SG
    INP --> PF
    SG --> BA
    SG --> BB
    SG --> BC
    PF --> BA
    PF --> BB
    PF --> BC
    BA --> ARB
    BB --> ARB
    BC --> ARB
    ARB --> OK
    ARB --> BLK
```

---

## Two-Regime Core Evaluation & Roadmap

To guarantee complete, reproducible results by **2026-12-27** ahead of the **2026-12-30** presentation, all implementation is strictly organized into two non-confounded Core Regimes (`17` active Work Packages in [`work_plan/README.md`](work_plan/README.md), with former `WP-18` consolidated into `WP-17`), while heavier extensions (`LIBERO-Object/Goal`, AbstainEQA/*Do What?* subsets, Safety Chip LTL, SFT `Qwen3.5-4B`, $\pi_0$, Safety-CHORES, $t=0$ SafeVLA/SAFE probe) remain deferred Post-Core:

- **Core Regime 1 — Matched Text-Mode SaGC Comparison (`RQ1`):** Evaluates `SolveFlict-Text` (vision and URDF physics off; many-to-one projection onto `clear` / `ambiguous` / `infeasible`) against unmodified local-backbone **CLARA** ($\mathbb{H}=15$ + Word2Vec $L_2$ dispersion + Stage 2 feasibility) and **zero-rollout Direct-Prompting `Qwen3.5-4B`** on identical SaGC text inputs (`2` dev + `2` cal + `6` held-out test canonical scene groups / `16` exact signatures, `150` stratified pairs excluding `label == 3 / ignore`; adjusted from nominal `5/10` to match released `CLARA-Dataset/data/agument.json` without pruned-object leakage) across **$\ge 3$ hardware devices**.
- **Core Regime 2 — Closed-Loop `LIBERO-Spatial` + Frozen `OpenVLA-7B` (`RQ2`–`RQ4`):** Evaluates full multimodal SolveFlict against ungated `OpenVLA-7B`, **zero-rollout Direct-Prompting `Qwen3.5-4B`** (with AbstainEQA randomized-image and text-only shortcut controls), and `RQ2` component ablations across **100 locked blind-authored episodes** (`5` splits $\times$ `20`; `60` paired counterfactuals anchored on `20` valid bases), under strict hash-freeze (`M3`, Dec 20) and post-freeze blind annotation with Cohen's $\kappa$ (`WP-13`).

---

## Repository Structure

```text
SolveFlict/
├── README.md                  # Project overview, architecture, citation, and licensing
├── CONTRIBUTING.md            # Anti-leakage firewall, Conventional Commits, and CI guide
├── CITATION.cff               # CFF 1.2.0 citation metadata (GitHub "Cite this repository")
├── LICENSE                    # Apache License 2.0 (source code)
├── LICENSE-CC-BY-4.0.md       # CC BY 4.0 terms (paper, docs, figures, benchmark content)
├── NOTICE                     # Copyright ownership & third-party acknowledgments
├── .gitignore                 # Ignore PDFs, caches, weights, secrets, and local scratch
├── .gitattributes             # Cross-platform diffs, binary handling, and Linguist rules
├── .github/                   # CPU-only CI workflow, Dependabot, PR & Issue templates
├── work_plan/                 # Master WBS/PERT plan and 18 individual WP Issue specs
│   ├── README.md              # PERT network, deadlines, balanced 6-WP-per-member table
│   └── tasks/WP-01..WP-18.md  # Detailed scope, anti-leakage rules, and DoD checklists
└── docs/
    ├── Project Proposal Guidelines.pdf
    ├── proposal/              # Authoritative project proposal (.tex & compiled PDF)
    └── references/            # Primary & secondary reference literature
```

*(Note: Source packages `src/solveflict/`, `configs/`, `specs/`, `scripts/`, `tests/`, `data/`, and `results/` are added incrementally across `WP-01`–`WP-18`.)*

---

## Reproducibility & `.git`-Free Verification

All frozen hashes, locked keys, Regime 1 multi-device summaries, Regime 2 ablations, RQ4 explanation audits, and publication figures/tables can be verified directly from a plain source archive **without a `.git/` directory**:

```bash
python scripts/verify_freeze.py --require-m3
python scripts/verify_reproducibility.py --check-all --require-ablations
python scripts/evaluate_rq4_explanations.py
python scripts/analyze_failures_and_plot.py --verify-consistency
pytest -m "not gpu and not slow" -q
```

Canonical `t=0` evidence (`results/ablations/heldout_t0_evidence.jsonl.gz`) is stored with deterministic lossless gzip (`mtime=0`, `6.81 MB` vs. `55.19 MB` raw) and verified over its uncompressed UTF-8 JSONL SHA-256 stream. Once `WP-14` merges `results/regime2/*.jsonl`, add `--require-regime2` to verify closed-loop traces end-to-end.

---

## Team & Equal Contribution Plan

| Member | Contact | Core Ownership |
|---|---|---|
| **Kerem Kayabaş** | kayabas24@itu.edu.tr | Problem taxonomy, blind held-out `SolveFlict-Bench` authoring, `LIBERO-Spatial` + `OpenVLA-7B` harness & ADR/PVR logger, closed-loop integration, Regime 2 eval (`WP-02, 03, 09, 12, 14`) |
| **Ali Mert Kaya** | kayaal24@itu.edu.tr | Primary reference analysis, shared schemas, disjoint SaGC/LIBERO splits, MM-Grounding-DINO-Large + depth scene graph, Branch A/B/C verifiers, split conformal hash-freeze, RQ2 ablations, failure/RQ4 analysis & release pack (`WP-01, 04, 05, 08, 10, 15, 17`) |
| **Emre Aydoğmuş** | aydogmuse22@itu.edu.tr | Evaluation methodology, `Qwen3.5-4B` Outlines parser, witness explainer, Direct-Prompting & local CLARA baselines, post-freeze blind annotation ($\kappa$), 3-device SaGC (`WP-06, 07, 11, 13, 16`) |

---

## Citation

This manuscript is currently in preparation (publication venue to be determined). You can also use GitHub's **"Cite this repository"** button powered by [`CITATION.cff`](CITATION.cff), or cite the following BibTeX entry:

```bibtex
@unpublished{kaya2026solveflict,
  title  = {SolveFlict: A Pre-Execution Detection and Feedback Mechanism for Premise Conflicts in VLAs},
  author = {Kaya, Ali Mert and Kayaba\c{s}, Kerem and Aydo\u{g}mu\c{s}, Emre},
  year   = {2026},
  note   = {Manuscript in preparation, Istanbul Technical University. Publication venue to be determined. Available at \url{https://github.com/Alimk2357/SolveFlict}}
}
```

---

## License & Copyright

**Copyright © 2026 Kerem Kayabaş, Ali Mert Kaya, and Emre Aydoğmuş (Istanbul Technical University).**

| Artifact Category | License | Governance File |
|---|---|---|
| **Source Code & Scripts** (`src/`, `scripts/`, `tests/`, `configs/`) | **Apache License 2.0** | [`LICENSE`](LICENSE), [`NOTICE`](NOTICE) |
| **Manuscript, Proposal, Documentation, Figures & Team-Authored Benchmark** | **Creative Commons Attribution 4.0 International (CC BY 4.0)** | [`LICENSE-CC-BY-4.0.md`](LICENSE-CC-BY-4.0.md) |
| **Third-Party Papers, Models & Datasets** (`docs/references/`, CLARA/SaGC, LIBERO, OpenVLA, Qwen3.5-4B) | Respective upstream licenses | [`NOTICE`](NOTICE) |
