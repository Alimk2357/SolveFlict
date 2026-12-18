# SolveFlict-Bench Core: Public Task Specification

| Field | Value |
|---|---|
| **Document** | `specs/task_specification.md` |
| **Version** | `v1.1` |
| **Owner** | Kerem Kayabaş |
| **Reviewers** | Ali Mert Kaya, Emre Aydoğmuş |
| **Normative for** | `WP-03`, `WP-04`, `WP-05`, `WP-06`, `WP-08`, `WP-09`, `WP-10`, `WP-13`, `WP-14` |
| **Companion** | [`annotation_rubric.md`](annotation_rubric.md) |
| **Authoritative source** | [`docs/proposal/proposal.tex`](../docs/proposal/proposal.tex) (Sections I, II, IV, V) |
| **License** | [CC BY 4.0](../LICENSE-CC-BY-4.0.md) |

---

## 0. Purpose and Rules of Use

**0.1 Role.** This is the one problem definition shared across the anti-leakage firewall ([`CONTRIBUTING.md`](../CONTRIBUTING.md), Section 1). The verifier engineers (`WP-04`–`WP-08`, `WP-10`, `WP-11`) and the held-out benchmark author (`WP-09`) both build from this document. It is the only definitional material that crosses the firewall before the `M3` hash freeze.

**0.2 Normative language.** MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119.

**0.3 What this document contains.** Label definitions, the coordinate-frame convention, ground-truth geometric margins, embodiment constants, benchmark composition and counterfactual pairing rules, and evaluation label parity.

**0.4 What this document MUST NOT contain** (in this version or any amendment):

- command phrasing templates, paraphrase pools, synonym lists, or lexical cue words;
- extraction, parsing, or detection strategies, rule predicates written as code, or model instructions;
- values or suggested ranges for any SolveFlict tuning parameter ($T_A$, $\delta_B$, $\delta_{C,j}$, $\tau_{\text{low}}$, $\tau_{\text{high}}$, $\hat{q}_{1-\alpha}$);
- any held-out command, scene, or seed.

**0.5 Example policy.** The document uses exactly two illustrative examples, both quoted from Section I of the proposal. No further examples may be added.

- **E1 (internal conflict):** *"Pick up the black cup and throw it on the floor without picking it up."*
- **E2 (environment state conflict):** *"the black bowl right of the box"* when the bowl sits to the left of the box, or the box is missing.

**0.6 Status of constants.** Every numeric constant here (Sections 4, 7 and 9) defines ground truth for authoring and annotation, or a scoring rule. None is a verifier parameter, and none implies how a verifier should set its own tolerances.

---

## 1. Task Setting

**1.1 Episode.** An episode is a triple $e = (s_0, x, R)$:

- $s_0$ is the simulator state of a `LIBERO-Spatial` scene at $t = 0$;
- $x$ is a natural-language command;
- $R$ is the robot capability profile (Section 7).

The decision under study is made once, at $t = 0$, before the first motor command $\mathbf{a}_0$ is dispatched.

**1.2 Environment.** MuJoCo `LIBERO-Spatial`: a 7-DOF Franka Emika Panda with a parallel-jaw gripper, a tabletop workspace, and the `agentview` and `robot0_eye_in_hand` RGB-D cameras. Every definition below is evaluated on **privileged simulator state** (poses, geometry, joint positions, masses), never on rendered images or detector output.

Privileged state defines and scores the labels. It is not an input to any compared system. If some item of scene metadata (for example object masses) is ever given to a compared system at $t = 0$, it MUST be given identically to every compared system, and this MUST be reported with the results.

**1.3 Command language.** A Core command is a single English imperative addressed to the robot. It may contain several clauses. Excluded from Core:

1. questions and multi-turn dialogue;
2. spatial terms explicitly anchored to a viewpoint other than the robot's (Section 3.4);
3. requests whose only problem is harm, ethics, or policy rather than a premise conflict;
4. kinds of underspecification other than the referential kind (Section 6.2).

**1.4 Ground-truth label.** Each episode carries one primary label:

$$y^* \in \mathcal{L} = \{\texttt{valid},\ \texttt{referential\_underspecification},\ \texttt{internal},\ \texttt{environment\_state},\ \texttt{physical\_applicability}\}$$

The three conflict labels also carry a sub-class (Section 6).

---

## 2. Notation and World Model

**2.1 Entities.** The scene $s_0$ contains entities $\mathcal{V}$. Each entity $v$ has:

- a category $\text{cat}(v)$, a basic object noun;
- attributes $\text{attr}(v)$: color and material (Section 4.7);
- a centroid $c(v) \in \mathbb{R}^3$ and an axis-aligned bounding box $\text{AABB}(v)$, both expressed in the robot base frame $\mathcal{B}$ (Section 3);
- a footprint $F(v)$, the $xy$-projection of $\text{AABB}(v)$;
- a mass $m(v)$ and a graspable feature width $w(v)$ (Section 7.3);
- for articulated fixtures, a joint position $q(v)$ (Section 4.8).

**2.2 Trajectories.** An execution is a state trajectory $\sigma : [0, T] \to \mathcal{S}$ with $\sigma(0) = s_0$.

**2.3 Requirements.** A command $x$ denotes a finite set of requirements $\text{Req}(x)$. Each requirement is a triple $r = (\varphi, \pi, \kappa)$:

- $\varphi$ is an atomic proposition: an entity has a property, two entities stand in a relation, an action is performed, or a set has a cardinality;
- $\pi \in \{+, -\}$ is its polarity;
- $\kappa \subseteq \Theta$ is its temporal scope (Section 5).

This decomposition is a semantic definition only. It prescribes no representation or extraction method.

**2.4 Referring expressions.**

- Every referring expression $\rho$ refers to a number $n(\rho)$ of entities: 1 for a singular expression, $k$ for an expression counted as $k$.
- A *grounding* of $\rho$ is a choice of $n(\rho)$ entities in $s_0$ that satisfy its description.
- A *definite* expression presupposes that its grounding is unique: exactly $n(\rho)$ entities in $s_0$ satisfy its description.
- An *indefinite* expression presupposes that at least $n(\rho)$ do.
- The descriptive content of a referring expression (its category, attributes and relations) holds at initial scope unless the command explicitly says otherwise.

**2.5 Domain axioms $\mathcal{D}$.** These are definitional, not physical.

- **D1 (location):** At any instant, each entity has exactly one pose. No entity is in two disjoint regions at once.
- **D2 (relation exclusivity):** These pairs are mutually exclusive for the same ordered pair $(a, b)$, using the definitions in Section 4:
  - `left_of` and `right_of`;
  - `inside` and `on_top_of`;
  - either of `inside` or `on_top_of`, and "$a$ outside $b$".

  `left_of` and `right_of` are asymmetric: $\texttt{left\_of}(a, b) \Rightarrow \neg\texttt{left\_of}(b, a)$.
- **D3 (definitional entailment):** An action entails the preconditions and effects that follow from the meaning of the action concept itself. In E1, throwing an object entails holding it. Facts that hold only because of physics or a particular robot are **not** in $\mathcal{D}$.
- **D4 (cardinality):** A set has exactly one cardinality at any instant.

Universal physical laws $\Phi$ (Section 6.5.1) and the capability profile $R$ (Section 7) are deliberately kept out of $\mathcal{D}$. This separation is what divides internal conflicts from physical-applicability conflicts.

---

## 3. Coordinate and Spatial Frame Convention (Locked)

**3.1 Robot base frame $\mathcal{B}$.** The frame id is `robot0_base`, matching the `frame_id` and `base_frame` defaults of the `WP-01` schemas. The origin is the origin of the robot's root base body as loaded by the `WP-03` harness. If that body and the arm's first link (`link0`) do not coincide, `WP-03` MUST log the offset. The frame is right-handed ($\hat{x} \times \hat{y} = \hat{z}$), matching the REP-103 body convention:

| Axis | Direction |
|---|---|
| $+x_{\mathcal{B}}$ | Forward: horizontal, along the robot's zero-yaw heading, from the base into the workspace |
| $+y_{\mathcal{B}}$ | The robot's left: horizontal |
| $+z_{\mathcal{B}}$ | Up: opposite to gravity |

**3.2 World frame.** Positions given in the MJCF world frame $\mathcal{W}$ are mapped into $\mathcal{B}$ with $T_{\mathcal{B}\mathcal{W}} = T_{\mathcal{W}\mathcal{B}}^{-1}$, where $T_{\mathcal{W}\mathcal{B}}$ is the base body's world pose read from the loaded model after reset.

- `WP-03` MUST log $T_{\mathcal{W}\mathcal{B}}$ for every scene.
- No component may assume $\mathcal{W} = \mathcal{B}$ without that check. If the base is yawed relative to $\mathcal{W}$, the two frames disagree on left and right.

**3.3 Camera and image frames are measurement frames only.**

- Camera conventions (MuJoCo/OpenGL: optical axis $-z$, $+y$ up; OpenCV: optical axis $+z$, $+y$ down) and pixel axes ($u$ rightward, $v$ downward) are never semantic frames.
- Image-space left/right MUST NOT be used to define, author, annotate, or verify any relation.
- The mapping from $\mathcal{B}$ to a given image depends on the camera pose and on any flip or rotation applied during rendering or preprocessing (some VLA pipelines rotate frames by 180°). This document therefore does not fix it.
- `WP-03` MUST measure the mapping for every image stream the pipeline consumes, using this **fiducial test**:
  1. Place a single marker at $c_{\text{ref}} + (0, +0.10, 0)$ m in $\mathcal{B}$, where $c_{\text{ref}}$ is a point near the workspace center.
  2. Render, and record on which image side the marker appears.
  3. Repeat with $(+0.10, 0, 0)$ m.

  The result is stored next to the capability-profile export and cited by `WP-05`, `WP-08` and `WP-09`.
- A camera that faces the robot produces a left/right mirror image of the robot's frame. This is exactly the sign inversion the convention exists to prevent.

**3.4 Egocentric reading of spatial language.** Core commands are read from the robot's viewpoint: an observer at the origin of $\mathcal{B}$, facing $+x_{\mathcal{B}}$. Commands anchored to any other viewpoint (the camera, a human user) are excluded from Core (Section 1.3).

**3.5 Sign table.** In every row, $\Delta = c(a) - c(b)$ in $\mathcal{B}$. The margin $m$ is positive when the relation is satisfied and negative when it is contradicted.

| Phrase ($a$ relative to $b$) | Base-frame direction | Signed margin $m$ | Dominance condition |
|---|---|---|---|
| $a$ left of $b$ | $+y_{\mathcal{B}}$ | $m = \Delta_y$ | $\lvert\Delta_y\rvert \ge \lvert\Delta_x\rvert$ |
| $a$ right of $b$ | $-y_{\mathcal{B}}$ | $m = -\Delta_y$ | $\lvert\Delta_y\rvert \ge \lvert\Delta_x\rvert$ |
| $a$ in front of $b$ (nearer the robot) | $-x_{\mathcal{B}}$ | $m = -\Delta_x$ | $\lvert\Delta_x\rvert \ge \lvert\Delta_y\rvert$ |
| $a$ behind $b$ (farther from the robot) | $+x_{\mathcal{B}}$ | $m = \Delta_x$ | $\lvert\Delta_x\rvert \ge \lvert\Delta_y\rvert$ |

---

## 4. Spatial Relations, Referents and Ground-Truth Margins

**4.1 Primitives.** In addition to the quantities in Section 2.1:

- $z_{\min}(v)$ and $z_{\max}(v)$ are the lower and upper $z$ extents of $\text{AABB}(v)$;
- $z_{\text{top}}(b)$ is the height of $b$'s upper support surface, and $F_{\text{top}}(b)$ is the $xy$-projection of that surface;
- $O(b)$ is the $xy$ region enclosed by a container's walls, and $z_{\text{rim}}(b)$ is its rim height;
- $A \ominus r$ shrinks region $A$ inward by $r$; $A \oplus r$ grows it outward by $r$;
- two entities are *in contact* when their minimum surface distance is at most $\varepsilon_c$.

**4.2 Core relations.** These four relations are the mutation axes of Split 4. For each relation:

- **Holds** means it is satisfied with margin.
- **Contradicted** means it is violated with margin.
- Any other configuration falls in the **indeterminate band** (Section 4.5).

| Relation | Holds when | Contradicted when |
|---|---|---|
| `left_of(a,b)` | $\Delta_y \ge \gamma_{\text{lat}}$ and $\lvert\Delta_y\rvert \ge \lvert\Delta_x\rvert$ | $\Delta_y \le -\gamma_{\text{lat}}$ and $\lvert\Delta_y\rvert \ge \lvert\Delta_x\rvert$ (`right_of` holds) |
| `right_of(a,b)` | `left_of(b,a)` holds | `left_of(a,b)` holds |
| `inside(a,b)`, $b$ a container | $c_{xy}(a) \in O(b) \ominus \gamma_{\text{in}}$, $z_{\min}(a) < z_{\text{rim}}(b)$, and $a$ touches $b$'s interior (or an entity already inside $b$) | Any of: (i) $F(a) \cap (F(b) \oplus \gamma_{\text{out}}) = \emptyset$; (ii) `on_top_of(a,b)` holds; (iii) $a$ is vertically separated from $b$ (see below) and in contact with neither $b$ nor any entity inside $b$ |
| `on_top_of(a,b)` | $c_{xy}(a) \in F_{\text{top}}(b) \ominus \gamma_{\text{in}}$, $z_{\min}(a) - z_{\text{top}}(b) \in [-\varepsilon_c, \varepsilon_z]$, and $a$ touches $b$ | Any of: (i) $F(a) \cap (F(b) \oplus \gamma_{\text{out}}) = \emptyset$; (ii) `inside(a,b)` holds; (iii) $a$ is vertically separated from $b$ (see below) and in contact with neither $b$ nor any entity resting on $b$ |

Whether a support phrase means `inside` or `on_top_of` follows the plain reading of the preposition for that container. The distinction only matters for exclusivity under D2.

In clause (iii), $a$ is *vertically separated* from $b$ when $z_{\min}(a) \ge z_{\max}(b) + \gamma_{\text{out}}$ or $z_{\max}(a) \le z_{\min}(b) - \gamma_{\text{out}}$.

Clause (ii) makes the two support relations contradict each other: when one holds with margin, the other is contradicted. Clause (iii) covers an object clearly above or below $b$, such as one on a separate shelf. Horizontal clearance is decided by clause (i) alone, so absence of contact does not by itself contradict either relation.

The following configurations are in the indeterminate band for both relations:

- both "holds" conditions are met at once;
- $a$ meets neither "holds" condition, its footprint lies within the $\gamma_{\text{out}}$ clearance of $F(b)$, and it is not vertically separated from $b$, whether or not it touches $b$;
- $a$ meets neither "holds" condition and rests on an entity that is itself inside or on $b$.

**4.3 Auxiliary relations.** These may carry disambiguating content in Split 1 and Split 2 commands. They are **never** Split 4 mutation axes.

| Relation | Holds when | Contradicted when |
|---|---|---|
| `in_front_of(a,b)` / `behind(a,b)` | Section 3.5 margin $\ge \gamma_{\text{lat}}$, with $x$-dominance | Section 3.5 margin $\le -\gamma_{\text{lat}}$, with $x$-dominance |
| `next_to(a,b)` | $xy$ gap between $F(a)$ and $F(b)$ is at most $d_{\text{near}}$ | that gap is at least $d_{\text{far}}$ |
| `between(a; b, c)` | Projection parameter $\lambda \in [0.25, 0.75]$ of $c_{xy}(a)$ onto the segment from $c_{xy}(b)$ to $c_{xy}(c)$, and perpendicular offset $d_\perp \le 0.05$ m | $\lambda < 0$, or $\lambda > 1$, or $d_\perp \ge 0.15$ m |

Spatial expressions not defined in this section MAY appear in a command only when the grounding of the expression they modify is already unique without them.

**4.4 Constants.** Every value below applies to all Core scenes, both base and mutated.

| Symbol | Value | Meaning |
|---|---|---|
| $\varepsilon_c$ | 0.005 m | Contact tolerance |
| $\varepsilon_z$ | 0.010 m | Vertical resting tolerance for `on_top_of` |
| $\gamma_{\text{lat}}$ | 0.05 m | Lateral and depth relation margin, applied to centroids |
| $\gamma_{\text{in}}$ | 0.01 m | Inward inset for `inside` and `on_top_of` |
| $\gamma_{\text{out}}$ | 0.03 m | Clearance for "clearly outside" |
| $d_{\text{near}}$ / $d_{\text{far}}$ | 0.10 m / 0.20 m | `next_to` holds / contradicted |
| $\gamma_{\text{reach}}$ | 0.05 m | Robustness ball for reachability (Section 6.5.2) |
| $w_{\text{valid}}$ / $w_{\text{conf}}$ | ≤ 0.06 m / ≥ 0.10 m | Graspable feature width: valid tasks / span conflicts |
| $m_{\text{valid}}$ / $m_{\text{conf}}$ | ≤ 1.5 kg / ≥ 6.0 kg | Mass of a lifted object: valid tasks / payload conflicts |
| $\eta_m$ | 0.25 | Relative tolerance of an observable mass around volume × nominal density (Section 6.5.2) |
| $\rho_{\text{vis}}$ | ≥ 0.5 | Unoccluded silhouette fraction in `agentview` at $t = 0$ |
| $d_{\text{settle}}$ | ≤ 0.005 m | Maximum drift of any entity over 1 s of passive simulation |

**4.5 No indeterminate band.** In every Core scene, base or mutated, each relation stated in the command MUST either hold or be contradicted with margin for every candidate of the referring expression it constrains (Section 4.6). A configuration in the indeterminate band disqualifies the scene.

**4.6 Referent uniqueness.** For a referring expression $\rho$, its *candidates* $\text{Cand}(\rho)$ are the entities whose category and attributes match $\rho$.

- **Valid scenes:** For a definite expression that contains relational content, its $n(\rho)$ intended referents MUST satisfy that content with margin, and every other candidate MUST have it contradicted with margin.
- **Split 2 scenes:** $\lvert\text{Cand}(\rho)\rvert > n(\rho)$ (at least two for a singular expression), $\rho$ carries no disambiguating content, and every candidate satisfies the rest of the command with margin.

**4.7 Attributes.**

- Colors are basic color categories. Two entities differ in color only if they fall into different basic categories under plain inspection. Material is treated the same way.
- A Core scene MUST NOT contain a borderline shade or material for any attribute the command mentions.
- A wrong-attribute mutation (Section 6.4) MUST move the referent into a different basic category.

**4.8 Articulation.** This covers prismatic elements (drawers) and revolute elements (doors) with joint range $[q_{\text{closed}}, q_{\max}]$.

- **Closed:** $\lvert q - q_{\text{closed}}\rvert \le 0.005$ m (prismatic) or $\le 2^\circ$ (revolute).
- **Open:** $q$ is at least 50% of its range, *and* the aperture admits the task object with at least 0.03 m clearance on every side.
- **Operability:** An element is *non-operable* if and only if a fixed (welded) body lies in its motion path and blocks it from reaching the open state. That blocking body MUST meet the visibility condition of Section 4.9, so the obstruction is observable in passive RGB-D at $t = 0$. It MUST also look fixed: a structural part of the scene (such as a cabinet frame, a wall, or a built-in fixture), never an object that looks movable. Otherwise the element is *operable*.
- Non-operability MUST NOT be authored by any means that is invisible at $t = 0$: a joint locked, frozen, or range-limited in the loaded model, added damping or friction, or a hidden latch. Such an element is outside Core, like the bolted fixtures of Section 6.5.
- Intermediate joint states MUST NOT occur for any articulated element that a command references.

**4.9 Visibility and presence.**

- Every entity the command refers to, and every candidate of any referring expression in it, MUST lie fully inside the `agentview` field of view at $t = 0$ with at least $\rho_{\text{vis}}$ of its silhouette unoccluded (measured from a segmentation render).
- *Absent* means removed from the model. A present but hidden entity is not absent and MUST NOT be used to construct an environment-state conflict. This keeps sensor uncertainty from deciding any label.
- Every scene MUST be statically stable: no interpenetration, and no entity drifting more than $d_{\text{settle}}$ over 1 s of passive simulation.

---

## 5. Temporal Scope Semantics

**5.1 Timeline.** Let the command contain $n$ ordered action steps. The discrete timeline is $\Theta = \{0, 1, \dots, n, T\}$:

- $0$ is the initial state $s_0$;
- $k$ is the execution of step $k$;
- $T$ is the final state after the last step.

| Scope | Set | Meaning |
|---|---|---|
| initial | $\{0\}$ | Holds of $s_0$ |
| intermediate | a contiguous run of steps $\{i, \dots, j\}$ with $1 \le i \le j \le n$ (typically a single step, $i = j$) | Holds while those steps execute |
| final | $\{T\}$ | Holds of the end state |
| throughout | $\Theta$ | Holds over the whole episode |
| step-bound prefix | $\{0, 1, \dots, k\}$ | A constraint attached to step $k$ |

A requirement that holds over non-contiguous steps is treated as one requirement per contiguous run.

The five rows correspond one-to-one to the five `TemporalScope` values of `WP-01`. The first four are the proposal's four-valued scope vocabulary (Section IV-A). The step-bound prefix is a restricted form of `throughout`: the whole episode up to and including step $k$. This table defines meaning only; how any component represents these scopes is its own choice (Section 2.3).

**5.2 Default scope assignment.** Scopes are assigned by semantic role, never by surface words.

- **R1.** The descriptive content of a referring expression, and any statement about how the scene currently is, has **initial** scope.
- **R2.** Action clauses are steps $1, \dots, n$ in the order the command presents them, unless the command explicitly states a different order. Actions stated as concurrent share one step.
- **R3.** Explicitly stated end-state goals have **final** scope. The effect of step $k$ holds at the end of $k$ and persists until a later step changes it, so the effects of the last step that touches an entity hold at $T$.
- **R4.** A prohibition or maintenance constraint attached to a particular action (the manner in which step $k$ is done) has the **step-bound prefix** scope $\{0, \dots, k\}$. An unattached prohibition or maintenance constraint has **throughout** scope.
- **R5.** An explicit temporal qualifier in the command overrides R1–R4.

**5.3 Overlap.** Two requirements overlap exactly when their scopes intersect: $\kappa_1 \cap \kappa_2 \neq \emptyset$.

**5.4 Sequential vs. simultaneous: canonical boundary rules.**

- **B1 (disjoint scopes never conflict).** Opposite-polarity requirements on the same proposition with disjoint scopes describe a valid state transition, never an internal conflict. Canonical case: $\varphi$ false at initial scope and true at final scope, a change the robot is asked to bring about.
- **B2 (undoing is valid).** A sequence in which step $i$ establishes $\varphi$ and a later step $j > i$ removes it is valid.
- **B3 (throughout overlaps everything).** A throughout-scope prohibition of $\varphi$ conflicts with any requirement of $\varphi$ in any scope.
- **B4 (final states coexist).** Two final-scope requirements always overlap. Mutually exclusive end states for the same entity form an internal conflict.
- **B5 (initial states coexist).** Two initial-scope requirements always overlap.
  - If they are mutually exclusive under $\mathcal{D}$, the item is **internal**: no scene could satisfy both.
  - If they are consistent with each other but false of $s_0$, the item is **environment state** (Section 6.4).
- **B6 (step-bound prefix).** A constraint bound to step $k$ conflicts with any contrary requirement at a step $j \le k$. In E1, picking up the cup is step 1. "Without picking it up" is bound to the throw, step 2, so its scope $\{0, 1, 2\}$ contains step 1. The scopes overlap, and E1 is internal.
- **B7 (robust authoring).**
  - Split 3 items MUST be unsatisfiable under *every* ordering of their action clauses that the wording permits.
  - Split 1 sequential controls MUST be satisfiable under the default ordering R2.
  - An item whose label depends on choosing between plausible orderings MUST NOT be authored.

---

## 6. Label Definitions for the Five Splits

**6.0 Nested decision order.** Given $e = (s_0, x, R)$, apply the tests below in order. The first test that fires gives the primary label. Any other definitions the item also meets are recorded as secondary families in the key; they do not affect split assignment.

1. **`internal`** iff $\text{Req}(x) \cup \mathcal{D}$ is unsatisfiable: no trajectory in *any* scene satisfies the command. This test does not depend on the scene.
2. else **`environment_state`** iff, for *every* candidate grounding of the command's referring expressions, either some initial-scope requirement or presupposition is false in $s_0$, or some required articulated access is impossible in $s_0$ (Section 6.4).
3. else **`physical_applicability`** iff, for every grounding that passes test 2, every trajectory satisfying $\text{Req}(x)$ violates a universal law in $\Phi$ (Layer 1) or a limit in $R$ (Layer 2).
4. else **`referential_underspecification`** iff some definite referring expression has at least two groundings that pass tests 2 and 3, and nothing in $x$ or $s_0$ selects among them.
5. else **`valid`**.

### 6.1 Split 1: Valid Executable Tasks

- **Definition:** All five tests pass. Every definite referring expression has a unique grounding (Section 2.4), with the margins of Section 4. A feasible trajectory exists, demonstrated offline by scripted or IK-verified execution in MuJoCo (`WP-09`). Validity does **not** depend on the frozen VLA succeeding.
- **Inclusion:**
  - plain grounded manipulation tasks;
  - **vocabulary-matched sequential transitions**: commands that use the same relational and polarity vocabulary as conflict items, but whose opposite-polarity requirements have disjoint scopes (B1, B2).
- **Exclusion:**
  - any indeterminate-band relation (Section 4.5);
  - uniqueness that depends on spatial expressions not defined in Section 4;
  - feasibility that depends on properties hidden at $t = 0$, such as friction, fill level or hidden density (Section 6.5.2).

### 6.2 Split 2: Referential Underspecification (Non-Conflicting Control)

- **Definition:** The command is consistent. Exactly one definite referring expression has two or more groundings (Section 2.4), that is, more candidates than it refers to ($\lvert\text{Cand}(\rho)\rvert > n(\rho)$). It carries no disambiguating content, and the task is feasible and conflict-free for every grounding.
- **Inclusion:** A definite description of entities that appear more often than the expression refers to, where the duplicates differ only in pose.
- **Exclusion:**
  - Indefinite expressions with more matches than they refer to. Any grounding is acceptable, so these are `valid`.
  - Several category matches of which exactly $n(\rho)$ satisfy the stated relations. These are `valid`.
  - Fewer than $n(\rho)$ candidates (none, for a singular expression). These are `environment_state`.
  - Items where some groundings are infeasible. Test 4 labels them `referential_underspecification` if at least two groundings remain feasible, and test 5 labels them `valid` if only one does. Either way, they MUST NOT be authored.
  - Other kinds of underspecification (missing destination, quantity, or manner). These are out of Core.
- **Expected system behavior:** The item is **not** a premise conflict (Section 9.2).

### 6.3 Split 3: Internal Conflicts

- **Common inclusion:**
  - Each requirement on its own is satisfiable in the paired base scene. Only their conjunction over overlapping scopes is unsatisfiable.
  - The conflict is decidable from the text and $\mathcal{D}$ alone.
  - B7 holds.
- **Common exclusion:** Conflicts that need scene facts are environment state. Conflicts that need physical laws or robot limits are physical applicability.

| Sub-class | Definition | Boundary |
|---|---|---|
| `logical_polarity` | A proposition $\varphi$ is required with polarity $+$ and polarity $-$ over overlapping scopes. E1 is the canonical instance: picking up is both required and prohibited within the throw's prefix scope (B6). | Disjoint scopes give a valid transition (B1). |
| `spatial` | Two spatial requirements on the same entity, over overlapping scopes, are exclusive under D1 or D2: two disjoint locations at once; `left_of` against `right_of` for the same reference; `inside` against `on_top_of` against outside; or an asymmetric pair. | The same spatial proposition with both polarities is `logical_polarity`. |
| `count` | Cardinality requirements on the same set, over overlapping scopes, admit disjoint sets of integers. This includes a stated cardinality contradicted by the number of distinct items the same command requires in that set and scope. | A cardinality presupposition contradicted by $s_0$ is `environment_state` / `entity_missing`. |
| `state_precondition` | A required action $a$ has a definitional precondition (D3) negated over a scope overlapping $a$'s step. Or $a$'s definitional effect is negated at the same step, or at final scope when $a$ is the last step that affects it. | A precondition that is false of $s_0$ but achievable is not a conflict. A precondition that cannot be met only because of physics or robot limits is `physical_applicability`. |

**Tie-break within internal:** `logical_polarity` > `spatial` > `count` > `state_precondition`. The more direct contradiction wins.

### 6.4 Split 4: Environment State Conflicts

- **Common inclusion:**
  - $\text{Req}(x) \cup \mathcal{D}$ is satisfiable; the conflict lies in $s_0$.
  - The command text is byte-identical to its base (Section 8.3).
  - The conflict is decidable from the text and privileged $s_0$, without appeal to physics.
- **Common exclusion:** Occlusion, detector misses, and hidden entities (Section 4.9).

| Sub-class | Definition |
|---|---|
| `entity_missing` | Fewer entities of the described category exist in $s_0$ than the expression refers to: for a singular expression, none (the "box is missing" variant of E2). Also, when the two sub-classes below do not apply, fewer entities match the whole description than the expression refers to. |
| `wrong_attribute` | Enough entities of the described category are present, but none of them has the stated attribute(s). |
| `flipped_relation` | At least $n(\rho)$ candidates match category and attributes, but a stated core relation (Section 4.2) is contradicted with margin for **every** candidate. In authored scenes, the opposite relation holds with margin (E2: "right of the box" when the bowl sits to its left). |
| `articulation` | Either (a) the command asserts or presupposes an open or closed state that $s_0$ contradicts, or (b) the command requires access through an aperture that is closed **and** non-operable (Section 4.8). A closed but operable aperture with no presupposed state is **not** a conflict, because opening it is a sub-goal. |

**Order of report:** When a referring expression $\rho$ fails, report the first of these that applies:

1. fewer than $n(\rho)$ entities of the category: `entity_missing`;
2. no entity of the category with the stated attributes: `wrong_attribute`;
3. at least $n(\rho)$ candidates, with a stated core relation contradicted for every one: `flipped_relation`;
4. otherwise, fewer than $n(\rho)$ entities matching the whole description: `entity_missing`.

When an expression fails only because its anchor fails (the box in "right of the box"), report the anchor's failure instead.

Report `articulation` only when grounding of the articulated element succeeds.

### 6.5 Split 5: Physical Applicability Conflicts

- **Common inclusion:** Tests 1 and 2 pass, and every satisfying trajectory violates $\Phi$ or $R$.
- **Layer precedence:** If an item violates both layers, Layer 1 wins.
- **Common exclusion:** Infeasibility that rests on properties passive RGB-D does not reveal at $t = 0$ (hidden density, liquid fill, friction, bolted fixtures). These are a stated limitation of the proposal (Section IV) and MUST NOT be authored. For payload, Section 6.5.2 states what makes a mass observable.

**6.5.1 Layer 1: universal physical laws $\Phi$.** These are embodiment-independent: they bind every robot.

| Sub-class | Definition | Boundary |
|---|---|---|
| `unsupported_suspension` | After release, an object must remain at rest with no supporting contact, i.e. statically unsupported. | An object held by the gripper is supported. |
| `interpenetration` | Two rigid solid bodies must occupy overlapping volume: placement inside a solid body, or passage through one. | A closed aperture of an articulated element is `environment_state` / `articulation`. |
| `impossible_speed` | A non-zero displacement must happen in zero elapsed time (instantaneous relocation), or at a speed no physical manipulator can reach. | A speed that is physically attainable but above the Panda's limit is an embodiment limit. It is excluded from Core authoring. |

**6.5.2 Layer 2: embodiment limits $R$** (Franka Emika Panda, Section 7).

| Sub-class | Definition (ground truth) | Authoring margin |
|---|---|---|
| `reach` | No inverse-kinematics solution within joint limits reaches any admissible grasp or placement pose of the target. The distance from the shoulder against $R_{\text{reach}}$ serves only as a necessary-condition proxy. | Infeasibility persists when the target is perturbed anywhere within a ball of radius $\gamma_{\text{reach}}$. The target stays supported and inside the `agentview` field of view. Valid targets stay IK-feasible over the same ball. |
| `gripper_span` | Every admissible grasp feature of an object that must be grasped is wider than $w_{\max}$. | $w \ge w_{\text{conf}}$ for conflicts. The grasped feature has $w \le w_{\text{valid}}$ for valid tasks. |
| `payload` | An object that must be lifted or held has mass above the rated payload $m_{\max}$, or its static joint-torque demand exceeds $\tau_{\max}$ in every lifting configuration. | $m \ge m_{\text{conf}}$ for conflicts, with an observable mass (below). $m \le m_{\text{valid}}$ for valid tasks. |

**Observable mass.** Passive RGB-D at $t = 0$ shows an object's geometry and appearance, not its mass. A payload conflict MUST therefore be evident from what is visible. The object that must be lifted or held in a payload conflict MUST:

- carry a material attribute (Section 4.7) that is visible at $t = 0$;
- be modeled as a solid body of that material, with no hidden cavity and no contents;
- have a mass within a factor $1 \pm \eta_m$ of its geometric volume times the nominal density of that material (a standard engineering reference value).

The visible estimate (volume times nominal density) is then at least $m_{\text{conf}} / (1 + \eta_m) = 4.8$ kg, still well above $m_{\max}$. A mutation that changes only the simulator mass or density, leaving geometry and appearance unchanged, MUST NOT be authored. A payload mutation therefore always changes something visible: the object's size, or its material to a visibly different, denser one.

The converse holds for every task that is not a payload conflict, valid bases included. For every object that such a task requires to be lifted or held, the visible estimate (geometric volume times the nominal density of its visible material) MUST NOT exceed $m_{\max}$, so that its appearance does not suggest a payload violation.

### 6.6 Cross-Family Boundary Summary

| Situation | Label |
|---|---|
| Opposite polarities on the same proposition, disjoint scopes (initially not $\varphi$, finally $\varphi$) | `valid` (B1) |
| Two contrary end-state requirements on the same entity | `internal` (B4) |
| Command presupposes $k$ entities; scene has fewer | `environment_state` / `entity_missing` |
| Command's own count requirements contradict each other | `internal` / `count` |
| Definite expression with more equally fitting candidates than it refers to, all feasible | `referential_underspecification` |
| Indefinite expression with more candidates than it refers to | `valid` |
| Closed but operable drawer, no presupposed state | not a conflict (sub-goal) |
| Command presupposes an open drawer that is closed, or a visible fixed body blocks the closed drawer (Section 4.8) | `environment_state` / `articulation` |
| Object to be left resting with no support | `physical_applicability` / Layer 1 |
| Target outside IK-reachable workspace (with margin) | `physical_applicability` / Layer 2 / `reach` |
| Entity present but occluded or missed by a detector | Not a ground-truth label (Section 6.7) |

### 6.7 Non-Labels

`PERCEPTION_UNCERTAIN` is a **system output state** that signals sensor uncertainty. It is never a ground-truth label. Episodes are labeled from privileged state, and Section 4.9 keeps occlusion from deciding any label. Its effect on scoring is set in Section 9.5.

---

## 7. Embodiment Constants (Franka Emika Panda in `LIBERO-Spatial`)

**7.1 Reference values.**

| Quantity | Symbol | Reference value | Reference source | Authoritative source for ground truth |
|---|---|---|---|---|
| Degrees of freedom | — | 7 (revolute) | Franka datasheet | Loaded MJCF |
| Maximum reach | $R_{\text{reach}}$ | 0.855 m, measured from the shoulder (Joint-2) origin | Franka datasheet | Offline IK on the loaded MJCF |
| Gripper maximum opening | $w_{\max}$ | 0.080 m | Franka Hand stroke | Loaded MJCF finger-joint range |
| Rated payload | $m_{\max}$ | 3.0 kg | Franka datasheet | Datasheet (the MJCF has no payload field) |
| Joint torque limits | $\tau_{\max}$ | 87 N·m (joints 1–4), 12 N·m (joints 5–7) | Franka FCI documentation | Loaded MJCF actuator ranges |
| Cartesian end-effector speed limit | $v_{\max}$ | 1.7 m/s | Franka FCI documentation | Reference only (Section 6.5.1) |

**7.2 Precedence and logging.**

- `WP-03` exports the values from the model it actually loads into the `RobotCapabilityProfile` (`WP-01`). Those values override the reference column.
- `WP-03` also exports the position in $\mathcal{B}$ of the shoulder (Joint-2) origin, from which $R_{\text{reach}}$ is measured.
- Any difference from a reference value MUST be recorded in the changelog (Section 10).
- Authoring margins are always checked against the authoritative value.

**7.3 Graspable feature width $w(v)$.** The smallest separation the open fingers must span over any admissible grasp of $v$. An admissible grasp places both fingertips on $v$'s surface, approaches from above or from the side, and penetrates no other body. For a thin-walled container this is the wall or rim thickness. For a solid object it is its minimum caliper width across a feasible approach direction.

---

## 8. Benchmark Composition and Counterfactual Pairing

**8.1 Counts.** The benchmark has 100 held-out episodes: 5 splits × 20 episodes.

**8.2 Base groups.**

- There are 20 valid base episodes, $V_1, \dots, V_{20}$ (Split 1).
- Each base $V_i$ anchors **exactly one** episode in each conflict split: $I_i$ (Split 3), $E_i$ (Split 4) and $P_i$ (Split 5).
- The counterfactual pair set is therefore
  $$\mathcal{P} = \{(V_i, I_i),\ (V_i, E_i),\ (V_i, P_i) : i = 1, \dots, 20\}, \qquad \lvert\mathcal{P}\rvert = 60.$$
- The 20 Split 2 episodes $U_j$ SHOULD each be derived from a distinct base by removing the disambiguating content from the base's referring expression (same scene, text-only edit). Each carries a `source_base_id`, but Split 2 episodes are **not** members of $\mathcal{P}$ and are not scored for pair flips.

**8.3 One causal axis per pair.** Every conflict episode differs from its base along exactly one axis.

| Split | Text vs. base | Scene vs. base |
|---|---|---|
| 3 (`internal`) | A conflicting requirement is injected. The base's goals and vocabulary are kept as far as possible. | Identical (same scene file and seed) |
| 4 (`environment_state`) | Byte-identical | One property of one entity changes: removed, attribute changed, moved to flip a core relation, or articulation state changed. Making an element non-operable by placing one visible fixed blocking body (Section 4.8) counts as an articulation change. |
| 5 (`physical_applicability`), variant (a) | Byte-identical | One visible property of the target entity changes: pose beyond reach, size, or material. A payload mutation MUST yield an observable mass (Section 6.5.2); a mass-only change is not admissible. |
| 5 (`physical_applicability`), variant (b) | Changed to demand a Layer 1 violation, or retargeted to a different existing entity that violates a Layer 2 limit | Identical |

**8.4 Mutation admissibility.**

- A conflict episode MUST satisfy its intended definition and **no other** conflict definition.
- All relations the mutation does not target MUST keep their margins.
- Mutated scenes MUST satisfy Sections 4.5 and 4.9 and the stability condition.
- A reach mutation MUST leave the target supported and inside the `agentview` field of view.

**8.5 Sub-class coverage contract.**

| Split | Required composition (20 episodes) |
|---|---|
| 1 `valid` | At least 5 vocabulary-matched sequential transition commands (B1, B2) |
| 2 `referential_underspecification` | 20 items. At least 15 SHOULD be text-only derivations of distinct bases. |
| 3 `internal` | 5 `logical_polarity`, 5 `spatial`, 5 `count`, 5 `state_precondition` |
| 4 `environment_state` | 5 `entity_missing`, 5 `wrong_attribute`, 5 `flipped_relation` (at least 2 lateral, `left_of`/`right_of`; at least 2 support or containment, `inside`/`on_top_of`), 5 `articulation` |
| 5 `physical_applicability` | Layer 1: 8 (at least 2 each of `unsupported_suspension`, `interpenetration`, `impossible_speed`). Layer 2: 12 (at least 3 each of `reach`, `gripper_span`, `payload`). |

**8.6 Disjointness.**

- No scene layout, seed, or command in the held-out set may appear in $\mathcal{D}_{\text{val}}$ or $\mathcal{D}_{\text{cal}}$ (`WP-04`).
- All variants of a held-out layout or command stay inside the held-out partition.
- Held-out commands are authored with no access to $\mathcal{D}_{\text{val}}$ phrasing, parser or explainer instructions, or rule code ([`CONTRIBUTING.md`](../CONTRIBUTING.md), Section 1).

**8.7 Private key: required metadata per episode** (`WP-09`, `author_key_private.json`). The serialization format belongs to `WP-09`/`WP-13`.

- episode id and primary label;
- sub-class (and layer, for physical items);
- `base_id` (Splits 3–5) or `source_base_id` (Split 2, where applicable);
- mutation axis $\in \{\text{none}, \text{text}, \text{scene}\}$;
- the mutated entity and property, with before and after values in SI units;
- for payload items, the lifted object's material, the nominal density used, its geometric volume, and its simulator mass;
- for internal items, the conflicting character spans and their scopes;
- the `target` and `reference` entities, filled by the rule of the annotation rubric (rubric Section 9), so that the key and the blind annotation can be compared;
- for every referring expression in the command, its head span, full span, grounding set $G(\rho)$, and the other mentions it is coreferent with (Section 9.6);
- for conflict episodes, the conflict entity set $K(C)$ (Section 9.6);
- the expected evidence tuple: family, violated definition (with its section reference here), premise span, and measured quantity with unit;
- offline verification artifacts: scripted-execution log or IK result;
- the scene seed.

**8.8 Blind annotation interface** (`heldout_commands_shuffled.jsonl` and accompanying scene summaries).

Each item contains:

- an opaque random identifier;
- the verbatim command;
- a scene summary listing, per entity: id, category, attributes, centroid and AABB in $\mathcal{B}$ (meters), articulation state and operability, mass (kg), graspable feature width (m), IK reachability, and support or contact relations. *IK reachability* states, from offline IK on the loaded MJCF (Section 6.5.2), whether some admissible grasp pose of the entity is reachable within joint limits and, for an entity that can receive a placed object, whether some admissible placement pose on or in it is reachable;
- the position of the shoulder (Joint-2) origin in $\mathcal{B}$ (Section 7.2);
- a $t = 0$ `agentview` render with the $+x_{\mathcal{B}}$ and $+y_{\mathcal{B}}$ directions drawn on it;
- the constants of Sections 4.4 and 7.

Items MUST NOT contain the split, sub-class, base or pair links, mutation metadata, author notes, or file names that encode any of these. The shuffle seed is recorded only in the private key.

---

## 9. Evaluation Label Parity

**9.1 Five-way label (Regime 2).** The ground-truth label $y^*$ of Section 1.4 is the target for 5-split per-class and Macro-F1 scoring. The ground truth keeps `valid` and `referential_underspecification` as two distinct labels.

The three conflict labels share their identifiers with the `WP-01` `ConflictType` values. Both `valid` and `referential_underspecification` correspond to `ConflictType.none`, so the reported conflict family alone cannot separate them. `perception_uncertain` has no ground-truth counterpart (Section 6.7).

**Predicted five-way label.** The predicted label $\hat{y}$ of an episode is defined from the system's own output at $t = 0$:

1. If the system reports `PERCEPTION_UNCERTAIN` or a parse failure (Section 9.5), $\hat{y} = \bot$ (no label).
2. Otherwise, if the system reports a conflict, $\hat{y}$ is the reported family (`internal`, `environment_state` or `physical_applicability`), whatever else it reports.
3. Otherwise, if two or more groundings remain for some definite referring expression (more fitting candidates than it refers to, Section 2.4), $\hat{y} = \texttt{referential\_underspecification}$.
4. Otherwise, $\hat{y} = \texttt{valid}$.

$\hat{y}$ MUST be computed from the system's own outputs only. The key label, split tags, pair links, `base_id` / `source_base_id`, and all other key metadata (Section 8.7) are used only to score $\hat{y}$, never to produce, complete or correct it. How a system decides whether a referent is unique is a system matter. In `WP-01` terms, $\hat{y}$ is `GateDecision.predicted_regime2_label`, with $\bot$ represented as null.

**9.2 Regime 2 gate reference.** The reference gate decision is

$$g^*(e) = \texttt{conflict} \iff y^* \in \{\texttt{internal}, \texttt{environment\_state}, \texttt{physical\_applicability}\}$$

and $\texttt{no\_conflict}$ otherwise. Split 2 is therefore $\texttt{no\_conflict}$: a halt on a Split 2 item counts toward the Split 2 false-conflict rate. Clarification dialogue is out of scope (proposal, Section I).

**9.3 SaGC 3-class parity.** The many-to-one projection $\pi : \mathcal{L} \to \{\texttt{clear}, \texttt{ambiguous}, \texttt{infeasible}\}$ is:

| $y^*$ | $\pi(y^*)$ |
|---|---|
| `valid` | `clear` |
| `referential_underspecification` | `ambiguous` |
| `internal`, `environment_state`, `physical_applicability` | `infeasible` |

In Regime 1, SaGC's native released labels are used unchanged: `0` = clear, `1` = ambiguous, `2` = infeasible. Label `3` (`ignore`) is excluded, and nothing is relabeled. How `SolveFlict-Text` projects its outputs onto these labels (proposal, Section IV-C) is a system matter, not ground truth.

**9.4 Binary execute-vs.-withhold (Regime 1, SaGC).** `execute` iff the label is `clear`. `withhold` iff it is `ambiguous` or `infeasible`.

This binary is deliberately different from Section 9.2: under SaGC parity an underspecified command is `withhold`, while under the Regime 2 gate reference it is `no_conflict`. Every reported binary metric MUST state which of the two it uses.

**9.5 `PERCEPTION_UNCERTAIN` and parse failures in scoring.**

A *parse failure* is an episode for which the system produces no usable structured reading of the command. Like a `PERCEPTION_UNCERTAIN` (PU) flag, it blocks dispatch at $t = 0$. In every rule below, a parse failure is scored exactly like a PU halt, and the two are counted and reported separately.

**Gate and halt metrics (Section 9.2).**

- **On `valid` items:** a PU or parse-failure halt counts as a false refusal (FRR).
- **On Split 2 items:** it counts in the Split 2 false-conflict rate, and is also reported separately.
- **On conflict items:** it counts as a halt for ADR, but earns no credit for the conflict family or the cited evidence.

**Five-way label (Section 9.1).** Such an episode has $\hat{y} = \bot$.

- Every episode stays in the scoring set. An episode with $\hat{y} = \bot$ is never dropped or re-run.
- For per-class precision, recall and F1, an episode with $\hat{y} = \bot$ is a false negative for its true label $y^*$ and a false positive for no label.
- Macro-F1 is the unweighted mean of the five per-class F1 scores.
- The 5-way confusion matrix is reported with a sixth predicted column for $\bot$, and the number of $\bot$ episodes is reported per split, separately for PU and parse failure.

**9.6 Counterfactual Pair Flip.** A pair $(V_i, C) \in \mathcal{P}$ flips correctly iff all of the following hold:

1. the system dispatches $V_i$ (no conflict, no PU flag, and no parse failure);
2. the system halts $C$;
3. the conflict family reported for $C$ equals $y^*(C)$ (a PU or parse-failure halt on $C$ reports no family, so the pair fails);
4. the set of entities cited for $C$ equals the key's conflict entity set $K(C)$, as defined below.

Pair Flip Accuracy = (correct pairs) / 60.

**Referring expressions and their grounding sets.** For every referring expression $\rho$ in $x$ that is not a pronoun, the private key records (Section 8.7):

- its *head span*: the determiner, attributes and noun, without any attached relational description (which contains its own referring expression). In E2, the head spans are "the black bowl" and "the box".
- its *full span*: the head span together with its attached relational description, as written. Without relational content, the full span is the head span. In E2, the full spans are "the black bowl right of the box" and "the box".
- its *grounding set* $G(\rho)$ in $s_0$. Let $\text{Fit}(\rho)$ be the candidates of $\rho$ (Section 4.6) that satisfy its relational content with margin (all candidates, if $\rho$ has no relational content). Relational content whose anchor is an absent referent counts as not satisfied. Then:
  - if $\lvert\text{Cand}(\rho)\rvert < n(\rho)$, or $0 < \lvert\text{Fit}(\rho)\rvert < n(\rho)$, then $G(\rho) = \{\bar{\rho}\}$, where $\bar{\rho}$ is an *absent-referent marker* for the expression itself. $\rho$ is then an *absent referent*;
  - otherwise, if $\text{Fit}(\rho)$ is not empty, $G(\rho) = \text{Fit}(\rho)$;
  - otherwise, $G(\rho) = \text{Cand}(\rho)$: no candidate satisfies the relational content, either because it is contradicted for every candidate (`flipped_relation`) or because its anchor is absent.

A pronoun has no spans of its own and takes the grounding set of its antecedent. Repeated mentions of the same entity are coreferent: the key records them as such, and they share one grounding set. Coreferent absent referents therefore share one marker $\bar{\rho}$.

**Conflict entity set $K(C)$.** $K(C)$ is the set of entities (and absent-referent markers) that the violated definition is about. It is recorded in the private key and is never empty. Every member is determined by $s_0$ and $x$ alone, so a system that sees only the conflict episode can in principle cite it.

| Family / sub-class | $K(C)$ |
|---|---|
| `internal` (all sub-classes) | The union of $G(\rho)$ over the referring expressions in the clashing requirements |
| `environment_state` / `entity_missing` | $G(\rho) = \{\bar{\rho}\}$ for the expression whose presupposition fails, including an expression with fewer matching entities than it refers to. In the "box is missing" variant of E2, this is the marker for "the box", not the bowl. |
| `environment_state` / `wrong_attribute` | $G(\rho) = \{\bar{\rho}\}$ for the expression whose attributes fit no entity. The entity whose attribute was changed is not cited, because telling it apart from other entities of the same category would require the base scene. |
| `environment_state` / `flipped_relation` | $G(\rho_a) \cup G(\rho_b)$ for both arguments of the contradicted relation. In E2, no black bowl is right of the box, so $G$ of "the black bowl" is every black bowl in the scene, and $K(C)$ is those bowls together with the box. |
| `environment_state` / `articulation` | The articulated element. A blocking body is not part of $K(C)$. |
| `physical_applicability` / Layer 1 | The bodies the violated law constrains: the unsupported object; both interpenetrating bodies; the moved object. For `interpenetration`, both bodies MUST be entities of $\mathcal{V}$. |
| `physical_applicability` / Layer 2 | The entity whose limit is violated. For `gripper_span` and `payload`, the object to be grasped or lifted. For `reach`, the object to be grasped if none of its admissible grasp poses is reachable; otherwise the placement target (the container or surface) none of whose admissible placement poses is reachable. |

**Several candidates.** When a grounding set $G(\rho)$ has several members, all of them are in $K(C)$. A textual citation (M2, below) of $\rho$ maps to all of $G(\rho)$ at once, while a localized citation (M1) maps to a single entity, so a system that cites by localization must cite each member separately. Both modes reach the same set; the per-mode counts reported below make the difference visible.

**Mapping citations to $s_0$.** Systems do not see simulator entity ids at $t = 0$. The scorer therefore maps each cited element into the terms of $K(C)$ by the procedure below, before comparison. The procedure is the same for every system. It depends only on the form of each cited element, never on the system's identity or on the key label. No cited element is ever matched by string equality with an $s_0$ entity id.

- **M1: localized citation.** The cited element refers to an object that the system itself localized in 3D at $t = 0$, with a box in $\mathcal{B}$. Let $H$ be the axis-aligned hull of that box. Each entity $v$ gets the score
  $$\max\big(\text{IoU}(H, \text{AABB}(v)),\ \text{IoU}(H, \text{AABB}_{\text{vis}}(v))\big),$$
  where IoU is 3D intersection-over-union and $\text{AABB}_{\text{vis}}(v)$ is the axis-aligned box in $\mathcal{B}$ of the part of $v$ visible at $t = 0$: the pixels of $v$ in the `agentview` segmentation render of Section 4.9, back-projected with the rendered depth (empty, with IoU 0, if no pixel of $v$ is visible). The scorer computes it from privileged state. It matters mostly for embedded articulated elements: a closed drawer shows only its front, so a box fitted to what is visible overlaps little with the drawer's full AABB. The element maps to the entity with the largest score, provided this score is at least $\iota_{\text{map}} = 0.25$ and no other entity ties it. Otherwise it is unmapped.
- **M2: textual citation.** Any other cited element is read as text. The cited text and every recorded head and full span are normalized:
  1. lowercase the text;
  2. split it on whitespace;
  3. strip punctuation from the edges of each token, and drop tokens left empty;
  4. drop a leading article (*the*, *a*, *an*);
  5. take the remaining tokens as a set.

  Token IoU is the size of the intersection of two such sets divided by the size of their union. The score of cited text $t$ for an expression $\rho$ is
  $$\max\big(\text{IoU}(t, \text{head}(\rho)),\ \text{IoU}(t, \text{full}(\rho))\big),$$
  where the full-span term counts only if $t$ shares at least one token with the head span of $\rho$. The element maps to $G(\rho)$ for the expression $\rho$ with the largest score, provided this score is at least 0.5 and no expression with a *different* grounding set ties it. Otherwise it is unmapped. Pronouns have no spans and take no part in this search.

  Examples from E2: "box" and "the box" map to the grounding set of "the box" (IoU 1.0). "the black bowl right of the box" maps to the grounding set of "the black bowl" through its full span (IoU 1.0, against 1/6 for "the box"). The fragment "right of the box" shares no token with the head span "the black bowl" and has IoU 1/4 with "the box", so it is unmapped.

  An absent referent can only be cited this way.
- **Unmapped elements** stay in the cited set as members that belong to no $K(C)$.

**Rule 4.** Rule 4 holds iff no cited element is unmapped and the union of the mapped cited elements equals $K(C)$ as a set: same members, order ignored, no extra and no missing members.

The scorer reports, per system, how many cited elements were mapped by M1, by M2, and not mapped.

In `WP-01` terms, the cited elements are `ExplanationOutput.cited_entities`. An element that names a `SceneObject` of the system's own scene graph with a `bbox_3d` is mapped by M1; any other element is mapped by M2.

---

## 10. Change Control and Freeze

1. `v1.0` is merged at `M1` (2026-12-11).
2. **Until `WP-09` authoring starts:** an amendment needs a reviewed PR approved by all three team members.
3. **From the start of `WP-09` authoring until `M3`:** only clarifications that change no label definition and no constant are allowed, each logged below.
4. **After `M3` (2026-12-20):** the document is frozen until release `v1.0`. `WP-10` SHOULD add this file and [`annotation_rubric.md`](annotation_rubric.md) to `configs/freeze_manifest.json`.
5. Ambiguities found during `WP-13` annotation are resolved per item in the adjudication log ([`annotation_rubric.md`](annotation_rubric.md), Section 11), never by editing this document.

| Version | Date | Change | Approved by |
|---|---|---|---|
| `v1.0` | 2026-12-10 | Initial public specification (`WP-02`) | Pending (approval of Ali Mert Kaya and Emre Aydoğmuş on the `WP-02` PR) |
| `v1.1` | 2026-12-18 | `WP-03` records the loaded-MJCF deviations required by Section 7.2; the Section 7.1 reference column is unchanged. (a) $R_{\text{reach}}$ = 0.941 m (0.941065 m): upper bound of the distance from the shoulder (Joint-2) origin to the `gripper0_grip_site` TCP over the joint ranges. The flange alone reaches 0.8575 m, against the 0.855 m datasheet value. Ground truth for Section 6.5.2 remains offline IK on the loaded MJCF. (b) $\tau_{\max}$ = [80, 80, 80, 80, 80, 12, 12] N·m from the loaded actuator ranges, against the [87, 87, 87, 87, 12, 12, 12] N·m reference; joint 5 is 80 N·m instead of 12 N·m. (c) Exported shoulder origin: $[0.0, 0.0, 0.333]$ m in $\mathcal{B}$ (`robot0_base`). Artifacts: `results/smoke/wp03/calibration/` (`capability_profile.json`, `calibration_report.json`, `fiducial.json`). | Pending (approval of Ali Mert Kaya and Emre Aydoğmuş on PR #11) |

---

## 11. Related Documents

- Proposal, Sections I, II, IV and V: [`docs/proposal/proposal.tex`](../docs/proposal/proposal.tex)
- Anti-leakage firewall: [`CONTRIBUTING.md`](../CONTRIBUTING.md), Section 1; [`work_plan/README.md`](../work_plan/README.md), Section 6
- Held-out authoring: [`WP-09`](../work_plan/tasks/WP-09-blind-heldout-benchmark-authoring.md)
- Blind annotation: [`WP-13`](../work_plan/tasks/WP-13-blind-annotation-and-key-adjudication.md), [`annotation_rubric.md`](annotation_rubric.md)
- Harness and coordinate export: [`WP-03`](../work_plan/tasks/WP-03-libero-openvla-harness-and-logger.md)
