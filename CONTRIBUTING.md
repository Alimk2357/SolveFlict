# Contributing to SolveFlict

Welcome to the **SolveFlict** research repository (`Alimk2357/SolveFlict`), supporting the YZV 406E Fall 2026 robotics term project and accompanying manuscript:  
*SolveFlict: A Pre-Execution Detection and Feedback Mechanism for Premise Conflicts in VLAs*.

Every team member and contributor must follow these rules across **branching, commits, anti-leakage scientific controls, reproducibility hygiene, CI checks, and dual-licensing**.

---

## 1. Scientific Integrity & Anti-Leakage Firewall

Because SolveFlict evaluates pre-execution neuro-symbolic detection against unseen natural-language paraphrases (`Branch A`) and paired counterfactual MuJoCo scenes (`Branch B` / `Branch C`), **preventing circular template leakage is mandatory**:

| Rule Phase | Verifier Engineers (Ali Mert, Emre) | Held-Out Benchmark Author (Kerem) | Enforcement Gate |
|---|---|---|---|
| **Pre-Freeze (`WP-01`–`WP-09`)** | Develop rules, `DeBERTaV3` checks, conformal quantiles, and `Qwen3.5-4B` prompts strictly on disjoint $\mathcal{D}_{\text{val}} / \mathcal{D}_{\text{cal}}$ (`WP-04`, `WP-05`, `WP-06`, `WP-07`, `WP-08`, `WP-11`). **NEVER view `WP-09`.** | Authors `WP-09` held-out episodes strictly from `specs/task_specification.md` (`WP-02`). **NEVER view `WP-04` dev phrasing, `WP-06`/`WP-07` prompts, or `WP-08` rule code.** | `WP-09` stays on an isolated **Draft PR** until `WP-10` merges. |
| **Hash Freeze (`M3`, `WP-10`)** | Freeze all rule files, prompt templates, pinned HF revisions, and calibrated scales into **`configs/freeze_manifest.json`** via SHA-256 digests. | Confirms `M3` tag/commit on `main` before opening `WP-09` outputs for blind annotation (`WP-13`). | CI (`repo-hygiene`) fails if frozen files change post-`M3`. |
| **Post-Freeze (`WP-12`–`WP-18`)** | Emre blind-annotates shuffled `WP-09` items (`WP-13`) against `specs/annotation_rubric.md` without viewing Kerem's key or model outputs; logs pre-adjudication **Cohen's $\kappa$**. | Logs all `LIBERO-Spatial` episodes honestly, keeping unsupported paraphrases and edge failures inside denominators (`WP-14`, `WP-17`). | Zero threshold/rule tuning after `M3` (`2026-12-20`). |

---

## 2. Issue-to-PR Workflow & Branch Naming

All implementation follows a strict **1 Work Package = 1 GitHub Issue = 1 Branch = 1 Pull Request** model tracked in [`work_plan/README.md`](work_plan/README.md).

### Branch Naming Pattern

```text
<type>/wp<NN>-<short-description>
```

For general repository maintenance outside a numbered WP, omit `wp<NN>-` (`<type>/<short-description>`).

- Lowercase **English ASCII** only; separate words with hyphens (`-`), never underscores.
- Allowed `<type>` prefixes match Section 3.2 (`feat`, `fix`, `exp`, `data`, `docs`, `test`, `refactor`, `chore`, `ci`, `style`).
- Link every PR to its issue via `Closes #<issue_number>` in the PR body ([`.github/pull_request_template.md`](.github/pull_request_template.md)).
- Delete feature branches after merge to keep `main` clean.
- Revise research manuscripts/proposals cleanly in place rather than accumulating `_final_v2` copies.

| Good | Bad | Why |
|---|---|---|
| `feat/wp08-verification-branches-abc` | `ali-branches` | Uses member name instead of task |
| `exp/wp16-regime1-sagc-multidevice` | `Exp/SaGC_Test` | Uppercase and underscores |
| `data/wp09-heldout-benchmark` | `final2` | Non-descriptive name |

---

## 3. Commit Messages & PR Titles

The repository uses **Conventional Commits** for both git commits and Pull Request titles:

```text
<type>(<scope>): <imperative summary>
```

### 3.1 Formatting Rules
- English, lowercase `<type>` and `<scope>`.
- Imperative mood (`add`, `fix`, `implement`, `freeze`, `evaluate`), no trailing period, $\le 72$ characters.
- Include a concise explanatory body paragraph whenever an experimental choice or firewall boundary is non-obvious.

### 3.2 Types & Allowed Scopes

| Type | Purpose | Example |
|---|---|---|
| `feat` | Model, perception, parser, branch, or gate implementation | `feat(branches): add Branch B 3D metric margin scorer` |
| `fix` | Bug fix in verification, coordinates, or evaluation script | `fix(branch-b): align base-frame lateral sign convention` |
| `exp` | Running Core Regime 1/2 evaluations, ablations, or timing passes | `exp(sagc): log 3-device Qwen3.5-4B vs CLARA timings` |
| `data` | Disjoint split manifests, `SolveFlict-Bench` items, or locked keys | `data(splits): partition SaGC into 5 dev and 10 test scenes` |
| `docs` | Paper text, `work_plan/`, `README.md`, `CONTRIBUTING.md`, figures | `docs(paper): add RQ4 witness faithfulness summary table` |
| `test` | CPU/unit tests or offline scene verification tests | `test(conformal): verify finite-sample coverage bounds` |
| `refactor` | Behavior-preserving cleanup | `refactor(parser): extract Outlines schema loader` |
| `chore` | Packaging, dependencies, config freeze manifests, git housekeeping | `chore(repo): add package scaffold and schemas` |
| `ci` | GitHub Actions workflows or templates | `ci: enforce SHA-256 freeze manifest verification` |
| `style` | Code/LaTeX/Markdown formatting (`ruff format`) with no logic change | `style(arbiter): apply ruff formatting` |

**Standard Scopes:** `perception`, `parser`, `branch-a`, `branch-b`, `branch-c`, `conformal`, `explainer`, `clara`, `baselines`, `libero`, `sagc`, `eval`, `ablation`, `plan`, `paper`, `repo`, `ci`.

---

## 4. Reproducibility & Large-File Hygiene

1. **Pin Seeds & Model Revisions:** Always pin Hugging Face model revisions (`Qwen/Qwen3.5-4B`, `OWLv2`, `DeBERTaV3`, `OpenVLA-7B`), RNG seeds, temperature/decoding settings, and PyTorch/CUDA versions in JSON experiment logs.
2. **Never Commit Heavy Binaries or Secrets:**
   - Do **not** commit neural model weights (`.pt`, `.pth`, `.safetensors`, `.bin`, `.ckpt`, `.onnx`), raw rollout videos (`.mp4`), API tokens, or `.env` files.
   - Commit lightweight reproducible artifacts: YAML/JSON manifests, JSONL episode traces, metrics summaries, and compact publication PDF/PNG figures.
3. **Never Alter Recorded Denominators:** Failed parses, timeouts (`OpenVLA`), unsupported blind paraphrases, and `PERCEPTION_UNCERTAIN` false refusals remain inside all evaluation denominators and are reported transparently.

---

## 5. CI Checks

Every Pull Request targeting `main` and every push to `main` runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml) on CPU-only Ubuntu runners. On Pull Requests, each job scopes strictly to files changed in the PR (passing cleanly with a skip notice when unrelated files change, while `configs/freeze_manifest.json` remains enforced across all PRs after `WP-10`). On pushes to `main` and manual runs, all four checks run across the full repository:

| Job | PR Scope & What It Verifies | Local Equivalent |
|---|---|---|
| `repo-hygiene` | Changed files only on PRs: `CITATION.cff` (only if edited), YAML/JSON syntax, blocked weights (`>25 MB` / `.pt`/`.safetensors`), real Git conflict markers (`<<<<<<<`/`>>>>>>>`), plus `configs/freeze_manifest.json` SHA-256 integrity across all PRs post-`WP-10` | Run Python YAML/JSON/checksum scripts locally |
| `python-lint` | Strict `ruff check` and `ruff format --check` across `src/`, `tests/`, `scripts/` (runs whenever `.py` or `pyproject.toml`/`ruff.toml` changes on PRs, and on all `main` pushes) | `ruff check src tests scripts && ruff format --check src tests scripts` |
| `python-unit-tests` | Strict CPU-only `pytest -m "not gpu and not slow"` across `tests/` (runs whenever `src/`, `tests/`, `scripts/`, `configs/`, or packaging files change on PRs, and on all `main` pushes) | `pytest -m "not gpu and not slow" -v` |
| `latex-check` | Changed `.tex` files in `docs/proposal/` or `paper/` on PRs (all `.tex` files on `main`): brace balance, file-level `$` math parity, exact environment counts, and `\cite`/`\bibitem` parity | Python static LaTeX checker |

All four checks must be green before merging any PR. GPU/simulator runs (`OpenVLA-7B`, `LIBERO-Spatial`, 3-device `Qwen3.5-4B`) are executed locally and documented with exact commands + output paths in the PR's *Verification Commands & Results* section.

---

## 6. Dual-Licensing & Attribution

SolveFlict uses an academic dual-licensing model owned by **Kerem Kayabaş, Ali Mert Kaya, and Emre Aydoğmuş (Istanbul Technical University)**:

- **Source Code (`src/`, `scripts/`, `tests/`, `configs/`):** Licensed under **Apache License 2.0** ([`LICENSE`](LICENSE) & [`NOTICE`](NOTICE)).
- **Manuscript, Proposal, Documentation, Figures & Team-Authored Benchmark Artifacts (`README.md`, `CONTRIBUTING.md`, `work_plan/`, `docs/proposal/`, `results/figures/`, `SolveFlict-Bench` prompts/annotations):** Licensed under **CC BY 4.0** ([`LICENSE-CC-BY-4.0.md`](LICENSE-CC-BY-4.0.md)).
- **Third-Party Artifacts (`docs/references/`, CLARA/SaGC, LIBERO, OpenVLA, Qwen3.5-4B, OWLv2, DeBERTaV3, Outlines):** Retain their original upstream copyrights and licenses; do not re-license third-party materials when contributing.
