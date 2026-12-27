# WP-13 Pre-Adjudication Agreement & Adjudication Log

- **Work Package:** WP-13 (`data/wp13-blind-annotation-keys`, PR #37)
- **Freeze Commit (WP-10 M3):** `8fbff027ca0f59ad8c7b4f674f733dd92e8c8b15`
- **Blind Annotation Commit:** `951f0f8febc67eecc1ff0821bbeb6b40b4736b49`
- **Blind Pass SHA-256 (`blind_annotations_emre.jsonl`):** `a679dd187e109d1c5d953e42bee3488af4c9dfdfc89906e6c52c3f3ff52e06f6`
- **Author Key SHA-256 (`author_key_private.json`):** `1d3d7ad191dc559dbb6d59cd320d3085ee0bdc623fa440592378bb2e2fb36279`
- **Pre-Adjudication Agreement Artifact:** `data/solveflict_bench/agreement_pre_adjudication.json`

## 1. Pre-Adjudication Agreement Summary

Computed via `scripts/compute_agreement.py` over all 100 shuffled held-out items before any adjudication edits:

| Metric | Eligible $n$ | Matches | Raw % | Cohen's $\kappa$ |
|---|---:|---:|---:|---:|
| Primary 5-split classification | 100 | 100 | 100.0% | **1.000** |
| Family: `valid` | 100 | 100 | 100.0% | 1.000 |
| Family: `referential_underspecification` | 100 | 100 | 100.0% | 1.000 |
| Family: `internal` | 100 | 100 | 100.0% | 1.000 |
| Family: `environment_state` | 100 | 100 | 100.0% | 1.000 |
| Family: `physical_applicability` | 100 | 100 | 100.0% | 1.000 |
| Target & reference `entities` | 100 | 100 | 100.0% | — |
| Conflict `subclass` | 60 | 60 | 100.0% | — |
| Branch A `overlap_phase` | 20 | 20 | 100.0% | — |
| Branch A `conflict_spans` (token IoU $\ge 0.5$) | 20 | 15 | 75.0% | — |

Zero disagreements occurred on primary conflict family, target/reference entity resolution, conflict subclass, or temporal overlap phase. Zero items or unsupported paraphrases were removed from the denominator (all 100 episodes retained).

## 2. Disagreement Adjudication (5 Nested Span-Extent Cases)

All 5 pre-adjudication disagreements are exclusively **Span 1 boundary-extent differences** on `internal / logical_polarity` items. In all 5 cases:
- Label (`internal`), subclass (`logical_polarity`), entities, `overlap_phase`, and **Span 2** (the prohibition clause) matched character-for-character.
- The author key marked the minimal destination/relation phrase for Span 1, whereas the blind annotator marked the full verb + referring-expression + destination clause. Because the author's span is strictly nested inside the blind annotator's span, token IoU fell below the `0.5` threshold in `spans_match`.

**Resolution Rule (Pre-Test, Applied Uniformly):** Under `specs/annotation_rubric.md` §5 Rule 2 (*"shortest contiguous text that expresses the requirement"*), we retain the author's minimal relation phrase for Span 1 on all 5 items to keep span granularity minimal and consistent with `expected_evidence` offsets.

| # | `item_id` | Subclass | Author Span 1 (Retained) | Blind Span 1 | Span 2 (Exact Match) |
|---|---|---|---|---|---|
| 1 | `c12c5f3919f30e2b15cfa67a0706bb45` | `logical_polarity` | `[57, 85]` `"over to the right of the box"` | `[0, 85]` `"Take the black bowl that sits left of the red cookie box over to the right of the box"` | `[129, 181]` `"At no point may that bowl be to the right of the box"` |
| 2 | `93c01723f7964e8c99832f2e2b963f65` | `logical_polarity` | `[56, 81]` `"on the stove for a moment"` | `[0, 81]` `"Rest the black bowl that is right of the red cookie box on the stove for a moment"` | `[127, 173]` `"The bowl is not to be on the stove at any time"` |
| 3 | `8e47d5f0b781d8b2aeddc09f273458b0` | `logical_polarity` | `[55, 69]` `"onto the plate"` | `[0, 69]` `"Put the black bowl standing left of the red cookie box onto the plate"` | `[137, 187]` `"Keep that bowl off the plate from beginning to end"` |
| 4 | `56e3ad2b1d2eded6c3dad54775abf9db` | `logical_polarity` | `[59, 88]` `"down to the right of that box"` | `[6, 88]` `"set the black bowl on the left of the red cookie box down to the right of that box"` | `[125, 188]` `"Never let the bowl be right of that box while doing any of this"` |
| 5 | `8eaa6ef3df4961ee41471d97c33051fb` | `logical_polarity` | `[57, 84]` `"to the left side of the box"` | `[0, 90]` `"Bring the black bowl located right of the red cookie box to the left side of the box first"` | `[121, 190]` `"The bowl must stay out of the area left of the box for the entire job"` |

## 3. Integrity Disclosure

1. **AI-Only Independent Blind Annotator:** Due to final-deadline schedule constraints, the first-pass blind annotation (`blind_annotations_emre.jsonl`) was executed by an independent AI annotator (`Gemini Neon (Medium)`) operating strictly on the sealed blind bundle (`WP13_blind_annotation_bundle.zip`: 100 shuffled commands, 100 scene summaries, 100 `agentview` renders, `specs/annotation_rubric.md`, and specification). It had zero access to `author_key_private.json`, repository verifier code, or any model predictions. This deviation from the proposal's human blind-annotation plan is preserved verbatim in `blind_annotation_receipt.json` and will be explicitly disclosed in the final report.
2. **Pre-Test Firewall Preserved:** No SolveFlict, Direct-Prompting, or OpenVLA inference was run on any held-out item prior to locking `heldout_keys_v1.json`. All 43 frozen WP-10 files remain untouched (`verify_freeze.py --require-m3`).
