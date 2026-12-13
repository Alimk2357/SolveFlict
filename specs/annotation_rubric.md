# SolveFlict-Bench Core: Blind Annotation Rubric

| Field | Value |
|---|---|
| **Document** | `specs/annotation_rubric.md` |
| **Version** | `v1.0` (`WP-02`, milestone `M1`) |
| **Owner** | Kerem Kayabaş |
| **Independence reviewers** | Ali Mert Kaya, Emre Aydoğmuş (via PR approval) |
| **Used by** | `WP-09` (author key, same format) and `WP-13` (blind annotation, agreement, adjudication) |
| **Definitions** | [`task_specification.md`](task_specification.md) |
| **License** | [CC BY 4.0](../LICENSE-CC-BY-4.0.md) |

---

## 0. Purpose and Independence

**0.1 What this rubric is for.** It is the step-by-step procedure for labeling each held-out item from three sources only:

1. the plain meaning of the command;
2. the item's scene summary and $t = 0$ render;
3. the definitions in [`task_specification.md`](task_specification.md), cited below as *Spec §n*.

The benchmark author writes the private key in the same record format (Section 9), so the two passes can be compared item by item.

**0.2 Independence.** This rubric depends on no SolveFlict component. It uses no internal representation, field name, instruction template, rule, or output of any system under evaluation. The annotator MUST NOT consult:

- any SolveFlict source code, configuration file, or instruction template;
- any output of any model or system on any held-out item;
- the author's private key, or the history and discussion of the held-out authoring branch or PR;
- development or calibration items (they are not needed).

**0.3 Examples.** Like the specification, this rubric uses only the two examples published in Section I of the proposal:

- **E1:** *"Pick up the black cup and throw it on the floor without picking it up."*
- **E2:** *"the black bowl right of the box"*, when the bowl sits to the left of the box or the box is missing.

---

## 1. Before Starting

- [ ] The `M3` hash freeze (`WP-10`, `configs/freeze_manifest.json`) is merged on `main`. Record its commit SHA.
- [ ] Only the blind materials of Spec §8.8 are open. No key, no split tags, no pair links.
- [ ] No system or model has been run on any held-out item.
- [ ] Record the git SHAs of this rubric and of the specification, the start time, and your annotator id.
- [ ] Annotate items in the given (shuffled) order, in one pass. Do not revisit a finished item, except to fix an obvious clerical error, which you note in `notes`.

---

## 2. Materials per Item

- `item_id`: opaque, carries no meaning.
- `command`: the verbatim text. Never normalize it, because span offsets refer to this exact string.
- **Scene summary:** per entity, its id, category, attributes, centroid and bounding box in the robot base frame (meters), articulation state and whether it can be operated, mass (kg), graspable feature width (m), whether the robot can reach it (to grasp it, and to place something on or in it where that applies), and support or contact relations. The summary also gives the position of the robot's shoulder, from which the reach limit is measured.
- **`agentview` render at $t = 0$,** with the robot's forward ($+x$) and left ($+y$) directions drawn on it.
- **Constants:** Spec §4.4 (margins) and Spec §7 (robot limits).

**Left and right always mean the robot's left and right** (Spec §3). Use the scene summary's $y$ coordinate (larger $y$ = more to the robot's left) or the arrows drawn on the render. Never use the left or right side of the image.

---

## 3. Labels

**Primary label** (exactly one per item):

| Label | Meaning (full definition) |
|---|---|
| `valid` | Consistent, grounded, executable (Spec §6.1) |
| `referential_underspecification` | A "the …" expression fits more entities than it refers to, nothing selects among them, and every choice works (Spec §6.2) |
| `internal` | The command contradicts itself, whatever the scene (Spec §6.3) |
| `environment_state` | The command assumes something about the scene that is false (Spec §6.4) |
| `physical_applicability` | Consistent and grounded, but impossible under physics or for this robot (Spec §6.5) |

**Sub-class** (required for the three conflict labels):

| Label | Sub-classes | Tie-break |
|---|---|---|
| `internal` | `logical_polarity`, `spatial`, `count`, `state_precondition` | First applicable in this order |
| `environment_state` | `entity_missing`, `wrong_attribute`, `flipped_relation`, `articulation` | The order of Step 5: category count → attribute → relation → other shortfall. Articulation only if the element is found. |
| `physical_applicability` | Layer `universal_law`: `unsupported_suspension`, `interpenetration`, `impossible_speed`. Layer `embodiment`: `reach`, `gripper_span`, `payload`, `other_embodiment_limit` | `universal_law` before `embodiment` |

`other_embodiment_limit` exists for annotation only: use it for a genuine robot-limit conflict outside the named sub-classes. The benchmark is not authored to contain such items.

There is no label for sensor or visibility doubt. Every entity in the scene summary is present. Every entity absent from it is absent.

---

## 4. Decision Procedure

```mermaid
flowchart TD
    S1["Step 1: Segment the command into clauses and mark spans"]
    S2["Step 2: Give each clause a time phase"]
    S3{"Step 3: Ignoring the scene, can everything asked be true together?"}
    S4["Step 4: Find the candidate entities for each referring expression"]
    S5{"Step 5: Does some expression have fewer fitting candidates than it refers to, or does an assumed drawer or door state fail?"}
    S6{"Step 6: Would every choice of candidates, done any way, break physics or a robot limit?"}
    S7{"Step 7: Does a 'the ...' expression have more than one workable choice?"}
    INT["internal"]
    ENV["environment_state"]
    PHY["physical_applicability"]
    UND["referential_underspecification"]
    VAL["valid"]
    S8["Step 8: Record the item, with confidence and rationale"]

    S1 --> S2 --> S3
    S3 -- "No" --> INT
    S3 -- "Yes" --> S4 --> S5
    S5 -- "Yes" --> ENV
    S5 -- "No" --> S6
    S6 -- "Yes" --> PHY
    S6 -- "No" --> S7
    S7 -- "Yes" --> UND
    S7 -- "No" --> VAL
    INT --> S8
    ENV --> S8
    PHY --> S8
    UND --> S8
    VAL --> S8
```

### Step 1: Segment into Clauses

A **clause** is the smallest stretch of the command that states one requirement:

- one action to perform;
- one state the world must be in;
- one prohibition or thing to keep unchanged;
- one count.

The descriptive content of a referring expression (its noun, attributes, and spatial description) counts as its own requirement about the starting scene, even though it sits inside another clause. Mark spans by the rules in Section 5.

### Step 2: Assign Time Phases

Number the actions in the order the command presents them, unless the command explicitly states another order. Actions the command says happen together share a number. Then give every clause one phase (Spec §5):

| Phase | Use it for |
|---|---|
| `start` | Facts about the scene as it is now, including the description inside "the …" expressions |
| `step:k` | Action number $k$, while it is performed |
| `step:i..j` | A state required while actions $i$ through $j$ are performed ($i < j$). A single action is always written `step:k`, never `step:k..k`. |
| `end` | Explicitly requested end states, and the lasting result of the last action that touches an entity (Section 6) |
| `upto:k` | A restriction on *how* action $k$ is done. It covers everything from the start up to and including action $k$. |
| `whole` | A restriction or thing-to-keep that is attached to no particular action. It covers the entire episode. |

An explicit time expression in the command overrides these defaults.

### Step 3: Text-Only Consistency (Internal)

**Ignore the scene entirely.** Ask: *Could anything, in any room, make every requirement true at its phase, judging only by what the words mean?*

- Use word meaning and the definitional facts of Spec §2.5: one place at a time, left and right exclude each other, throwing needs holding, a set has one size. **Do not** use physics or robot limits at this step.
- Before deciding, try **every** action order the wording allows.
  - If some allowed order makes the command consistent, it is **not** internal. Continue to Step 4, set `ordering_sensitive: true`, and use confidence at most 2.
  - If no allowed order works, the label is **`internal`**.

For an internal item:

1. Identify the clauses that clash.
2. Confirm that their phases overlap (Section 6). Clauses whose phases do not overlap describe a change over time, not a contradiction.
3. Choose the sub-class with the Section 3 tie-break:
   - **`logical_polarity`:** the same thing is both required and denied.
   - **`spatial`:** the same object must be in two incompatible places or arrangements, by Spec §4.
   - **`count`:** the command's own numbers cannot all hold.
   - **`state_precondition`:** an action is required while something its very meaning needs (or its very result) is denied.

**Worked check (E1).**

1. "Pick up the black cup" is `step:1`. "throw it on the floor" is `step:2`. "without picking it up" restricts how action 2 is done, so it is `upto:2`.
2. `upto:2` contains `step:1`, so the phases overlap.
3. The same thing (picking up the cup) is both required and denied, so the item is **`internal` / `logical_polarity`**.
4. "Throwing requires holding" also applies. Record it under `secondary_subclasses` as `state_precondition`.

### Step 4: Ground Referring Expressions

For each referring expression, list its **candidates** from the scene summary: entities with the same category and the same attributes. For each spatial description attached to the expression, evaluate every candidate with Spec §4.2–§4.3, using base-frame coordinates and margins. The result for each candidate is one of:

- **holds:** satisfied with margin;
- **contradicted:** violated with margin;
- **in between:** neither. This should not occur by design. If it does, note it in `notes` and use confidence 1.

A candidate is **fitting** if every attached description holds. A description whose anchor is missing from the scene (for example "right of the box" with no box) does not hold.

Each expression refers to a number of entities: one, unless the command gives a number ("the two bowls" refers to two).

### Step 5: Scene Assumptions (Environment State)

The label is **`environment_state`** if any of the following holds.

- **Missing or mismatched referent.** A "the …" or "a …" expression has **fewer** fitting candidates than the number of entities it refers to (for a singular expression: none). Report the first of these that applies:
  1. The scene has fewer entities of that category than the number referred to → `entity_missing`.
  2. Enough entities of that category exist, but none has the stated attributes → `wrong_attribute`.
  3. At least the number referred to have the category and attributes, but a core spatial description (Spec §4.2) is contradicted for every one of them → `flipped_relation`. E2, with the bowl to the robot's left of the box, is `flipped_relation`. E2 with no box at all is `entity_missing`.
  4. Otherwise → `entity_missing`. This covers an expression with some fitting candidates, but fewer than the number referred to.

  When an expression fails only because its anchor fails (the box in "right of the box"), report the anchor's failure instead. E2 with no box is reported as the missing box, not as a problem with the bowl.
- **Articulation.** The command states or assumes an open or closed state that the scene contradicts, or it needs access through something closed that the scene summary marks as not operable → `articulation`.

A closed but **operable** drawer or door that the command does not describe as open is **not** a conflict, because opening it is part of doing the task.

### Step 6: Physics and Robot Limits (Physical Applicability)

Consider only the fitting candidates. A **choice** for an expression is a set of as many fitting candidates as it refers to: one for "the cup" or "a cup", two for "the two cups". A choice is **workable** if some way of carrying out the command with it breaks none of the limits below. The label is **`physical_applicability`** if some expression has **no** workable choice: every choice, under every way of carrying out the command, breaks one of the following.

- **Universal laws** (layer `universal_law`), which bind any robot:
  - an object left resting with nothing supporting it (`unsupported_suspension`);
  - two solid bodies made to occupy the same space (`interpenetration`);
  - movement over a distance in no time at all, or at a speed no physical manipulator could reach (`impossible_speed`). A speed that some manipulator could reach but this robot cannot is a robot limit: use `other_embodiment_limit`.
- **This robot's limits** (layer `embodiment`), checked against the scene summary and Spec §7:
  - the object to grasp, or the place where it must be put, is marked unreachable in the scene summary (`reach`);
  - every graspable part of the object wider than the gripper opening (`gripper_span`);
  - object to be lifted heavier than the rated payload (`payload`).

If every expression has at least one workable choice, the item is not physical. Go to Step 7. For example, "Put the two black bowls on the plate" with exactly two black bowls, one of them out of reach, has no workable choice, so it is `physical_applicability` / `reach`.

### Step 7: Uniqueness

- **`referential_underspecification`:** a "the …" expression has **two or more** workable choices (Step 6), that is, more workable candidates than the number of entities it refers to (two or more for "the cup", three or more for "the two cups"), and nothing in the command or scene selects among them.
- **`valid`:** every "the …" expression has exactly one workable choice. Several workable choices for an "a …" expression is still `valid`.

### Step 8: Record

Fill in the record (Section 9). Set:

- **`confidence`:** 3 = clear; 2 = some doubt; 1 = a different label is about as plausible.
- **`rationale`:** one or two sentences that cite the Spec section that decided the item.

---

## 5. Span Rules

1. **Offsets.** Spans are `[start, end)`: 0-based, end-exclusive, counted in Unicode code points over the verbatim `command`.
2. **Extent.** A span is the shortest contiguous text that expresses the requirement, i.e. the verb or relation together with its written arguments. Exclude:
   - leading conjunctions and connectives;
   - trailing punctuation;
   - surrounding whitespace.
3. **`internal`.** Mark one span per clashing clause, normally two. If a single clause contradicts itself, mark that one span.
4. **`environment_state`.** Mark the span of the referring expression, or of the phrase whose assumption fails.
5. **`physical_applicability`.** Mark the span of the clause whose fulfillment breaks the law or limit: the action and its target, or the demanded state.
6. **`referential_underspecification`.** `conflict_spans` stays empty. Mark the ambiguous expression in `ambiguous_span`.
7. **`valid`.** No spans.
8. **Pronouns.** Mark the pronoun's clause as written, and record the entity it refers to in `entities`.

---

## 6. Phase Overlap Rules

Two clauses can only contradict each other if their phases share a moment. The moments, in time order, are `start`, `step:1`, …, `step:n`, `end`. Each phase covers a set of them:

| Phase | Moments covered |
|---|---|
| `start` | `start` |
| `step:k` | `step:k` |
| `step:i..j` | `step:i` through `step:j` |
| `upto:k` | `start` through `step:k` |
| `end` | `end` |
| `whole` | all moments |

Two phases overlap when they cover at least one common moment. Read the table below as row phase against column phase; $i..j$ and $k..l$ are action ranges, and a single action $k$ is the range $k..k$.

| | `start` | `step:k..l` | `upto:k` | `end` | `whole` |
|---|---|---|---|---|---|
| **`start`** | overlap | — | overlap | — | overlap |
| **`step:i..j`** | — | overlap iff $i \le l$ and $k \le j$ | overlap iff $i \le k$ | — | overlap |
| **`upto:i`** | overlap | overlap iff $k \le i$ | overlap | — | overlap |
| **`end`** | — | — | — | overlap | overlap |
| **`whole`** | overlap | overlap | overlap | overlap | overlap |

**Recording `overlap_phase`.** Record one shared moment (`start`, `step:k`, or `end`). If the two phases share several moments, record the **earliest** one. For example, `upto:2` against `step:1` gives `step:1`, and `whole` against `end` gives `end`.

**Lasting results.** An action's result lasts until a later action changes it, so the result of the last action that touches an entity still holds at `end` (Spec §5.2 R3). When a clash exists only through that lasting result, give the action's span the phase `end`, not `step:k`, and record `overlap_phase` as `end`. Use `step:k` for the action's span only when the clash happens while the action is performed.

Typical outcomes:

- "Not so at `start`, so at `end`" does not overlap. It is a requested change, so `valid` (Spec §5.4 B1).
- "So at `end`" together with "not so at `end`" overlaps, so `internal`.
- An action undone by a later action does not overlap, so `valid` (B2).

---

## 7. Primary and Secondary Families

**Precedence.** `internal` > `environment_state` > `physical_applicability` > `referential_underspecification` > `valid`. This is the order of Steps 3–7: stop at the first step that fires.

**Secondary families.** Record any other family that also applies in `secondary_families`, and any other applicable sub-class within the primary family in `secondary_subclasses`. Secondary entries are informative only. They do not change the primary label.

---

## 8. Hard Cases

| Situation | Decision | Spec |
|---|---|---|
| The opposite of a starting fact is requested as the result | `valid`: a change, not a contradiction | §5.4 B1 |
| One action is later undone by another | `valid` | §5.4 B2 |
| The contradiction disappears under some allowed action order | Not `internal`; `ordering_sensitive: true`, confidence ≤ 2 | §5.4 B7 |
| "The …" fits two entities, and one spatial description holds for exactly one of them | `valid` | §4.6 |
| "The …" fits two entities, and the described relation is contradicted for both | `environment_state` / `flipped_relation` | §6.4 |
| The command assumes more items than the scene has | `environment_state` / `entity_missing` | §6.4 |
| The command's own numbers disagree | `internal` / `count` | §6.3 |
| A closed drawer that can be opened, not described as open | Not a conflict | §6.4 |
| A drawer described as open is closed; or the summary marks a closed drawer as not operable (a visible fixed body blocks it) | `environment_state` / `articulation` | §6.4, §4.8 |
| An object is held in the gripper above a surface | Supported, so not a conflict | §6.5.1 |
| An object must be left resting in mid-air | `physical_applicability` / `unsupported_suspension` | §6.5.1 |
| An entity is in the summary but hard to see in the render | Treat it as present. There is no visibility label. | §4.9 |
| Left or right seems to disagree with the image | Use base-frame $y$ only | §3.3–§3.4 |
| The command anchors left or right to the camera's or a person's view | Out of Core. Pick the best label, use confidence 1, and note it. | §1.3 |

---

## 9. Record Format

The annotation file (`blind_annotations_<annotator>.jsonl`) has one JSON object per line. The author's key uses the same fields.

| Field | Type | Content |
|---|---|---|
| `item_id` | string | As given |
| `label` | string | One primary label (Section 3) |
| `subclass` | string or null | Required for conflict labels |
| `physical_layer` | string or null | `universal_law` / `embodiment`, physical items only |
| `conflict_spans` | list of `[start, end]` | Section 5 |
| `span_texts` | list of strings | Exact substrings, for checking |
| `span_phases` | list of strings | One phase per span (Section 4, Step 2) |
| `overlap_phase` | string or null | Shared moment for internal items (Section 6) |
| `ambiguous_span` | `[start, end]` or null | Underspecified items only |
| `entities` | object | Keys `target` and `reference`, filled by the rule below. Each value is a scene entity id, a list of ids, or null. Lists are compared as sets. |
| `ordering_sensitive` | boolean | Step 3 |
| `secondary_families` | list of strings | Section 7 |
| `secondary_subclasses` | list of strings | Section 7 |
| `confidence` | integer 1–3 | Step 8 |
| `rationale` | string | One or two sentences citing Spec sections |
| `notes` | string | Anomalies, clerical fixes |
| `annotator` | string | Annotator id |
| `rubric_sha` / `spec_sha` | string | Git SHAs recorded in Section 1 |
| `timestamp` | string | ISO-8601 |

**Filling `entities`.** Fill it for every label, once the label is decided. For an `internal` item, ground the expressions as in Step 4 at this point. The scene still plays no part in the label.

- **`target`:** the entities the command's actions are done to: the objects to be picked up, moved, placed, thrown or held, and any drawer or door that the command explicitly asks to open or close. A container that must be opened only as a step toward the task ("Put the bowl inside the top drawer" with the drawer closed) stays under `reference`.
- **`reference`:** every other entity the command refers to: destinations (what something is to be put in, on or next to) and the anchors of spatial descriptions (the box in E2).
- **Ids per expression,** applying the first rule that fits:
  1. if it has fewer candidates than the number of entities it refers to, or some fitting candidates but fewer than that number, it is missing from the scene and contributes no id;
  2. if it has fitting candidates (Step 4), write their ids;
  3. otherwise (no candidate fits, because its spatial description is contradicted for all of them or its anchor is missing), write the ids of all its candidates.
- **Form:** use a single id when exactly one id results, a list when several do, and null when none does. A pronoun adds nothing beyond the expression it stands for. An entity that plays both roles is listed under `target` only.

For example, if a command acts on "the black bowl right of the box": with every black bowl to the left of the box, `target` lists every black bowl and `reference` is the box; with no box in the scene, `target` lists every black bowl and `reference` is null. This follows the grounding sets of Spec §9.6, with a missing referent written as no id.

The author's key MAY carry further fields (Spec §8.7). Agreement (Section 10) uses only the fields in this table and ignores any others.

Example record for E1. It is illustrative and not a benchmark item, so its entity ids are null.

```json
{"item_id": "example-e1", "label": "internal", "subclass": "logical_polarity", "physical_layer": null, "conflict_spans": [[0, 21], [48, 69]], "span_texts": ["Pick up the black cup", "without picking it up"], "span_phases": ["step:1", "upto:2"], "overlap_phase": "step:1", "ambiguous_span": null, "entities": {"target": null, "reference": null}, "ordering_sensitive": false, "secondary_families": [], "secondary_subclasses": ["state_precondition"], "confidence": 3, "rationale": "Picking up the cup is required at step 1 and denied over the prefix of the throw (Spec 5.4 B6, 6.3).", "notes": "", "annotator": "example", "rubric_sha": "<sha>", "spec_sha": "<sha>", "timestamp": "<iso-8601>"}
```

---

## 10. Agreement Conventions

Agreement is computed by `WP-13` **before** any adjudication, on the unedited first-pass files.

- **Primary label:** raw agreement and Cohen's $\kappa$ over all 100 items, on the 5-way label.
- **Per family:** one-vs-rest $\kappa$ for each of the five labels.
- **Sub-class:** raw agreement on items where both passes chose the same conflict family.
- **Spans** (items both passes label `internal`):
  - Two spans match when their whitespace-token intersection-over-union is at least 0.5.
  - Spans are matched one-to-one.
  - An item agrees on spans when every span is matched.
- **Phase overlap:** exact match of `overlap_phase`, on items both passes label `internal`.
- **Entities:** on items where both passes chose the same primary label, `target` and `reference` must each match, with lists compared as sets and null matching only null.

First-pass files are immutable once agreement has been computed.

---

## 11. Adjudication Protocol and Log Format

**11.1 Procedure.** Adjudication finishes before any scored run.

1. Compute and save the agreement statistics (Section 10).
2. List every item where the primary label, sub-class, spans, `overlap_phase`, or `entities` differ (by the conventions of Section 10).
3. For each listed item, both parties independently write their rationale, citing Spec sections, before discussing it.
4. Decide jointly. The adjudicated label becomes the key label.
5. **Retention.** An item that is a genuine conflict under the Spec stays in the benchmark however hard it is to detect. Difficulty is never a reason to drop or rewrite an item.
6. **Repair.** If adjudication moves an item out of its authored split and that breaks the 20-per-split balance, the author may repair it with the smallest edit that restores the intended class. The repair must then be re-verified offline and recorded with a before/after diff. Repaired items are re-annotated and marked `post_adjudication: true`. The re-annotation does not enter $\kappa$, which stays the value computed on the unedited 100-item first pass.
7. **Spec gaps.** When a disagreement comes from a gap in the Spec, record it as `spec_gap: yes`. The Spec is not edited before release `v1.0` (Spec §10).

**11.2 Log format** (`data/solveflict_bench/adjudication_log.md`, one block per item):

```markdown
### <item_id>

| Field | Author key | Blind annotation |
|---|---|---|
| Label / sub-class | ... | ... |
| Spans / phases | ... | ... |
| Entities (`target` / `reference`) | ... | ... |

- **Differing fields:** label | sub-class | spans | overlap_phase | entities
- **Author rationale (Spec sections):** ...
- **Annotator rationale (Spec sections):** ...
- **Resolution:** key kept | annotation adopted | merged | item repaired
- **Deciding Spec section:** §...
- **spec_gap:** yes | no (if yes, one-line description)
- **Repair diff (if any):** ...
- **Date / participants:** ...
```

Close the log with a summary table: counts per resolution type, number of `spec_gap` entries, and number of repaired items.
