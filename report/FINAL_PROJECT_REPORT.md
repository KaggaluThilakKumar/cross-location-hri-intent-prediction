# Cross-Location Generalization of Human-Robot Interaction Intent Prediction

**A B.Tech Research Project Report**

Submitted by

**K. Thilak Kumar** (RAE24026)
**K. Sai Kowshik** (RAE24035)

Department of Robotics and Artificial Intelligence
Amrita Vishwa Vidyapeetham, Bengaluru

Academic Year 2026

---

## Abstract

Social and service robots that react only once a person has already engaged
them forfeit the opportunity to prepare — to orient, to clear a path, or to
begin a greeting a moment earlier. Anticipating interaction before it starts
is therefore a practically meaningful capability. The harder and less studied
question is whether such anticipation survives a change of physical
environment: a model that works only in the lobby it was trained in has little
value for a robot that will be redeployed.

This project investigates whether machine learning models trained on human
movement and human–robot relative-position information can predict upcoming
human–robot interaction in a *different* physical environment. Using the PAR-D
/ Shutter Interaction Dataset, which contains two separate lobby deployments
of the same robot, we train exclusively on Lobby 1 and evaluate exactly once,
after freezing every modelling decision, on the held-out Lobby 2 deployment.

The pipeline derives 351 base features per frame — skeleton joint orientations
expressed as quaternions and cyclical sine/cosine encodings, together with
robot- and cart-relative distances and angles — after deliberately removing
absolute pose channels that encode a per-lobby location fingerprint. Each 0.5
second observation window is summarised by the mean, standard deviation and
delta of every base feature, giving a 1,053-dimensional input to an XGBoost
classifier. The decision threshold of 0.4 was selected by five-fold,
session-level cross-validation within Lobby 1 only.

On the held-out Lobby 2 deployment the frozen model attains a positive-class
F1 of **0.3371** (precision 0.3135, recall 0.3645), PR-AUC of **0.2890** and
ROC-AUC of **0.8801** over 55,042 evaluation windows. The contrast between the
high ROC-AUC and the moderate F1 is the central finding: the learned
behavioural signal *ranks* interacting from non-interacting people well in an
unseen location, but a decision threshold calibrated in one location does not
transfer cleanly to another. Ablations confirm that the three-way temporal
representation is responsible for a substantial part of the transferable
signal (cross-location F1 rising from 0.2878 for mean-only to 0.3275 for
mean + std + delta under an identical split and threshold), and that short
observation windows transfer far better than long ones.

The report discloses, rather than conceals, a methodological limitation: the
orientation-pruning threshold of 0.6 was selected during an earlier
exploratory stage in which Lobby 2 performance had already been examined.
Lobby 2 was therefore not untouched throughout model development, and the
reported cross-location figures should be read as a plausible but slightly
optimistic estimate. A dedicated leakage-controlled re-run of that decision —
ten thresholds, five seeds, 250 cross-validation fits using Lobby 1 alone —
finds 0.6 statistically indistinguishable from every alternative above it and
significantly better than aggressive pruning, which corroborates the choice
without removing the original bias. A full working demonstration application,
a complete reproduction of the frozen evaluation, and an integrity audit of
every artifact accompany this report.

**Keywords:** human–robot interaction; intent prediction; cross-location
generalization; domain shift; skeleton-based behaviour analysis; temporal
feature aggregation; XGBoost; class imbalance; PAR-D dataset; social robotics

---

## 1. Introduction

### 1.1 Context

A robot stationed in a building lobby occupies a social space. People walk
past it, glance at it, slow down near it, change direction, and occasionally
approach and interact with it. From the robot's point of view, almost all of
this traffic is irrelevant: the overwhelming majority of people who enter its
field of view never interact with it at all. The small minority who do,
however, usually signal the approach before contact — by slowing, orienting
their torso, or closing distance along a direct line.

A robot that reacts only after interaction has begun is always a step behind.
If instead it could estimate, from a short window of observed movement, that
interaction is about to occur, it could prepare: turn its head, raise its
gaze, interrupt a low-priority task, or begin a greeting gesture. The quality
of the resulting interaction depends on timing as much as on content.

### 1.2 The gap this project addresses

Anticipatory interaction prediction is not itself a new task; the PAR-D
dataset was released precisely to support it and ships with its own machine
learning baselines. What existing work does not generally address is
*transfer*: models are trained and evaluated within a single deployment site.

This matters because deployment sites differ in exactly the ways that break
learned models. Lighting, floor plan, camera placement, the geometry of
approach paths, the density and direction of pedestrian traffic, the position
of doorways and furniture — all differ. A feature such as "the robot's
absolute x-coordinate" is perfectly predictive within one lobby and
meaningless in another. A model that has latched onto such a signal will score
well in cross-validation and fail completely on redeployment.

The question this project asks is therefore narrower and more demanding than
"can interaction be predicted?" It is: **how much of a model's anticipatory
performance survives a change of physical location, and which parts of the
representation are responsible for the part that survives?**

### 1.3 Terminology and scope

Two clarifications govern the whole report.

First, the prediction target `future_interaction` is an **observable dataset
label** supplied by the PAR-D annotations, marking that interaction follows
within the labelling horizon. It is used here as a **proxy for upcoming
interaction**. It is not a direct measurement of human psychological intent,
and no psychological claim is made anywhere in this work. Where the project
title and the literature use the word "intent", it should be read in this
operational sense.

Second, this project involves **no deployment on a physical robot and no
real-time camera or sensing system**. All experiments, and the accompanying
demonstration application, operate offline on recorded dataset samples. Timing
figures reported in Section 18 are model-inference benchmarks, not end-to-end
robot system latency.

### 1.4 Contributions

1. A **cross-location evaluation protocol** for anticipatory HRI interaction
   prediction: strict session-level splitting, training and all model
   selection confined to Lobby 1, and a single scored pass over the held-out
   Lobby 2 deployment after freezing.
2. A **leakage audit of the feature space** that identifies and removes
   absolute robot/cart pose and raw joint coordinates as per-lobby location
   fingerprints, and further prunes 33 location-shifted orientation features.
3. A **temporal-representation ablation** isolating the contribution of
   mean, standard deviation and delta aggregation to cross-location transfer.
4. An **observation-window study** that reports track retention alongside F1,
   making explicit the cost that longer windows impose on usable data.
5. A **fully reproduced and integrity-verified frozen result**, together with
   an interactive demonstration application that recomputes every reported
   figure from the stored artifacts rather than restating them.
6. An **explicit disclosure** of a selection-bias limitation in the
   feature-pruning threshold, with its implications for the strength of the
   generalization claim stated plainly.

---

## 2. Problem Statement

Given a short observation window of tracked human movement and human–robot
relative geometry recorded in one physical deployment of a social robot,
construct a binary classifier that predicts whether the observed person will
interact with the robot in the near future, and determine the extent to which
that classifier retains its predictive performance when applied, without any
adaptation, to a *different* physical deployment of the same robot.

Formally, let $\mathcal{D}_1 = \{(\mathbf{x}_i, y_i)\}$ denote windows drawn
from Lobby 1 and $\mathcal{D}_2$ denote windows drawn from Lobby 2, where
$\mathbf{x} \in \mathbb{R}^{1053}$ is the temporal feature representation of
one observation window and $y \in \{0, 1\}$ is the `future_interaction` label.
A model $f_\theta$ is fitted and all hyperparameters, thresholds and feature
decisions are selected using $\mathcal{D}_1$ alone. The quantity of interest is
the performance of $f_\theta$ on $\mathcal{D}_2$, and in particular its
degradation relative to within-location performance on a held-out portion of
$\mathcal{D}_1$.

The problem is made substantially harder by three properties of the data:

- **Severe class imbalance.** Roughly 4.8 % of Lobby 2 windows are positive
  (2,664 of 55,042). Accuracy is therefore useless as a metric; a model that
  always predicts "no interaction" achieves 95.16 % accuracy and an F1 of
  exactly zero.
- **Covariate shift between deployments.** The two lobbies differ in layout
  and camera geometry, so feature distributions shift even for behaviourally
  identical events.
- **Short observation horizons.** PAR-D tracking sessions are brief; requiring
  a long observation window discards a large fraction of tracks entirely.

---

## 3. Research Objectives

1. Develop a model that predicts `future_interaction` from short observation
   windows of skeleton and robot-relative pose data.
2. Evaluate Lobby 1 → Lobby 2 transfer under a strict session-level held-out
   split, with the final configuration selected using Lobby-1-only validation.
3. Compare three feature groups — skeleton-only, relative-position-only and
   fused — for robustness under transfer.
4. Study how observation-window duration (0.5 s – 4 s) trades track retention
   against predictive F1.
5. Compare three classifiers — Random Forest, Logistic Regression and XGBoost
   — under identical features and splits.
6. Evaluate with metrics appropriate to severe class imbalance — positive-class
   F1, precision, recall, PR-AUC, ROC-AUC and the confusion matrix — and never
   with accuracy.
7. Identify and remove features that act as location fingerprints rather than
   behavioural signals.
8. Produce a reproducible, auditable record of the frozen configuration and
   its single held-out evaluation.

---

## 4. Motivation and Significance

**Practical.** Redeployment is the normal case for service robots. A hospital
or campus operator who buys a robot expects it to work in more than one foyer.
If anticipatory models must be retrained with site-specific labelled data at
every new location, the operational cost of the capability may exceed its
value. Quantifying how much performance is lost on transfer is a prerequisite
for deciding whether per-site calibration is necessary and, if so, how much.

**Methodological.** Cross-location evaluation exposes a failure mode that
within-location cross-validation cannot. A model that keys on the robot's
absolute position in the room will appear excellent under a random or even a
session-level split within one lobby, because that position is constant and
perfectly correlated with the setting. Only an evaluation in a second physical
location reveals the dependence. This project found exactly such channels and
documents their removal in Section 10.2.

**Scientific.** The result reported here has a specific shape that is itself
informative: the ranking quality of the model transfers substantially better
than its calibrated decision rule. ROC-AUC remains high at 0.8801 across
locations while F1 at a fixed threshold is only 0.3371. This dissociation
suggests that the deployable form of such a system is a ranking or
priority signal with per-site threshold calibration, rather than a fixed
global cut-off — a design recommendation that could not be derived from
within-location experiments.

---

## 5. Literature Review

The work most directly relevant to this project falls into four groups:
datasets and models for anticipatory human–robot interaction, engagement
modelling in spoken dialog, action-intent anticipation from body cues, and
pedestrian intention estimation.

### 5.1 Anticipatory interaction in HRI datasets

**Thompson et al. (2024)** introduced the **PAR-D: People Approaching Robots
Database** at ICMI 2024, together with the anticipatory `future_interaction`
label used in this project. The dataset records two lobby deployments of the
Shutter robot with Azure Kinect skeleton tracking and synchronised robot pose.
The accompanying baselines include Random Forest and recurrent (GRU/LSTM)
models. Critically for the present work, the released evaluations use
**within-lobby splits**; the dataset makes a cross-deployment comparison
possible but does not itself report one.

**Abbate et al. (2024)** address the closely related task of predicting a
person's **intention to interact with a service robot**, using a
self-supervised formulation that avoids manual intent labelling. The work is
conducted within a single deployment site, so the question of transfer across
physical environments is not examined.

### 5.2 Engagement modelling in open-world dialog

**Bohus and Horvitz (2009)** developed probabilistic **models for multiparty
engagement in open-world dialog**, inferring when a person intends to begin,
maintain or end a conversational engagement with a situated system. The
emphasis there is on conversational engagement state rather than physical
approach geometry, and the deployment is single-site. The work remains an
important precedent for treating engagement as an inferable, anticipatable
state rather than a binary event detected after the fact.

### 5.3 Action and turn-taking anticipation from body cues

**Duarte et al. (2018)** demonstrate **action anticipation from gaze and arm
kinematics**, reading the intentions of both humans and robots in a
handover/placing scenario using Gaussian mixture modelling and regression on
an iCub platform. The setting is a single round-table scenario with a small
number of participants, and the anticipatory cues are fine-grained upper-body
kinematics rather than whole-body approach behaviour.

**Yang et al. (2022)** propose **gated multimodal fusion with contrastive
learning for turn-taking prediction in human–robot dialogue**, combining
modalities to anticipate conversational turn boundaries. Again the evaluation
is within a single interaction setting.

### 5.4 Pedestrian intention estimation

**Rasouli et al. (2019)** released **PIE**, a large-scale dataset and set of
models for **pedestrian intention estimation and trajectory prediction** from
an on-board vehicle camera. The task — predicting whether a pedestrian will
cross — is structurally analogous to anticipating robot interaction: a rare,
behaviourally-signalled, safety-relevant event inferred from short observation
of body motion. The viewpoint is single and vehicle-mounted, and
cross-environment transfer is not the evaluation axis.

### 5.5 Summary of the surveyed work

| Study | Setting / method | Cross-location evaluation |
|---|---|---|
| Thompson et al., ICMI 2024 (PAR-D) | Within-lobby split; RF and GRU/LSTM baselines on the dataset's anticipatory label | No |
| Abbate et al., 2024 | Self-supervised prediction of intention to interact; single site | No |
| Bohus & Horvitz, SIGDIAL 2009 | Multiparty engagement modelling for open-world dialog | No |
| Duarte et al., IEEE RA-L 2018 | Action anticipation from gaze and arm cues (GMM/GMR), iCub, single scenario | No |
| Yang et al., ICASSP 2022 | Gated multimodal fusion for turn-taking prediction in HRI dialogue | No |
| Rasouli et al., ICCV 2019 (PIE) | Pedestrian crossing-intent estimation, single on-board viewpoint | No |

---

## 6. Research Gap

Across the studies surveyed in Section 5, **none evaluates a model trained in
one physical deployment on a second, physically distinct deployment.** PAR-D
makes such an evaluation possible by providing two lobbies but reports
within-lobby results; every other surveyed study is single-site by
construction.

The gap this project addresses is therefore not the task of anticipatory
interaction prediction, which PAR-D already established with its own
baselines, but the **generalization protocol applied to that task**.
Specifically:

1. **Transfer is unmeasured.** The size of the performance drop from
   within-location to cross-location evaluation is not reported in the
   surveyed literature for this task.
2. **Feature-level location dependence is unaudited.** No surveyed work
   isolates which parts of a skeleton-plus-robot-pose representation encode
   behaviour and which encode the room.
3. **Observation-window analysis is not extended to trained models under
   transfer.** PAR-D sweeps visibility duration for its human-baseline survey;
   the trade-off between window length, track retention and *cross-location*
   F1 for trained classifiers is not characterised.

We state the contribution conservatively: anticipatory intent prediction is
not novel here. The cross-location protocol, the leakage audit and the
transfer characterisation are.

---

## 7. Proposed Methodology

The pipeline comprises seven stages, executed in order.

```
   Raw PAR-D sessions (two lobbies, Azure Kinect skeleton + robot pose, 5 Hz)
                                  |
   [1] Loading and cleaning  -->  per-track imputation, dead-column removal
                                  |
   [2] Session-level split   -->  Lobby 1: train / val      Lobby 2: held out
                                  |
   [3] Feature construction  -->  skeleton / relative / fused groups
       + leakage removal          absolute pose and raw joint xyz dropped
                                  |
   [4] Orientation pruning   -->  33 location-shifted features dropped
                                  --> fused_refined: 351 base features
                                  |
   [5] Temporal windowing    -->  0.5 s window, mean + std + delta
                                  --> 1,053-dimensional input
                                  |
   [6] Model selection       -->  Lobby-1-only validation and 5-fold
       (Lobby 1 ONLY)             session-level CV; threshold sweep
                                  |
                            [ FREEZE EVERYTHING ]
                                  |
   [7] Cross-location eval   -->  Lobby 2, scored exactly once
```

**Figure 1.** End-to-end methodology. The freeze point is the methodological
centre of the design: no decision made after it, and the held-out deployment
is scored only once, on the already-frozen configuration.

The deliberate design choices are:

- **Session-level, not row-level, splitting.** Consecutive frames of the same
  tracked person are heavily correlated. Splitting by row would place
  near-duplicate windows on both sides of the split and inflate every metric.
  The unit of splitting is the recording session (`seq_id`).
- **Removal of absolute pose before modelling,** rather than relying on the
  model to ignore it. Section 12 documents why this was necessary.
- **Model selection confined to Lobby 1,** so that the held-out deployment
  measures transfer rather than fit.

---

## 8. Dataset Description

The **PAR-D / Shutter Interaction Dataset** (Thompson et al., ICMI 2024,
Yale Interactive Machines Group) records people approaching and interacting
with the Shutter social robot across two separate building lobbies.

| Property | Value |
|---|---|
| Deployments | 2 lobbies (Lobby 1, Lobby 2) |
| Robot platform | Shutter (identical in both deployments) |
| Sensing | Azure Kinect-derived skeleton tracking plus robot and cart pose |
| Sampling rate | 5 Hz (resampled) |
| People tracked | 2,429 across both lobbies (per the dataset description) |
| Cleaned frame-rows | 111,161 (verified from `outputs/cleaned_data.parquet`) |
| Person-session units | 1,817 unique `(seq_id, pid)` tracked units |
| Sessions — Lobby 1 | 240 (used for train and validation) |
| Sessions — Lobby 2 | 498 (held-out cross-location test) |
| Prediction target | `future_interaction` (binary) |

**Table 1.** Dataset summary.

### 8.1 The target label

`future_interaction` is a binary annotation marking that the tracked person
interacts with the robot within the dataset's labelling horizon. It is an
observable, annotated property of the recording. Throughout this report it is
treated as a **proxy for upcoming interaction**, never as a measurement of
psychological intent.

### 8.2 Class balance

| Split | Windows | Positive | Negative | Positive rate |
|---|---:|---:|---:|---:|
| Lobby 1 validation (within-location) | 13,145 | 375 | 12,770 | 2.85 % |
| Lobby 2 test (cross-location) | 55,042 | 2,664 | 52,378 | 4.84 % |

**Table 2.** Class distribution of the evaluation splits after windowing.

The imbalance is severe in both splits. An always-negative (majority-class)
predictor achieves 95.16 % accuracy on Lobby 2 with an F1 of exactly 0.0000;
this is the reason accuracy is excluded from every results table in this
report.

---

## 9. Data Preprocessing

Preprocessing is implemented in `load_data.py` and produces
`outputs/cleaned_data.parquet`.

1. **Load and tag.** Per-session CSV exports of both deployments are read and
   tagged with a `source_lobby` field so that the location of every row is
   recoverable downstream.
2. **Stream alignment.** Skeleton, robot and cart streams are resampled to a
   common 5 Hz grid.
3. **Dead-column removal.** Columns that are constant, entirely missing, or
   raw string fields carrying no numeric signal are dropped.
4. **High-missingness removal.** Columns exceeding the missingness tolerance
   are dropped rather than imputed, on the grounds that imputing a mostly
   absent channel manufactures signal.
5. **Imputation.** Remaining gaps are filled per tracked unit by forward-fill
   followed by backward-fill, so that a value is only ever propagated within
   one person's own track. A per-column median is used as a final fallback for
   tracks that begin or end with a gap.

Per-track imputation matters here: filling across track boundaries would mix
one person's pose into another's, which is both physically meaningless and a
subtle form of leakage.

---

## 10. Feature Engineering

### 10.1 The three candidate feature groups

Columns are partitioned into two families by keyword, and a third group is
their union:

- **Relative** — columns matching any of `robot`, `dist`, `facing`, `to_cart`,
  `to_robot`, `within_min_distance`, `looking_at_robot`. These describe the
  geometry between the person and the robot or its cart.
- **Skeleton** — all remaining non-metadata feature columns, describing the
  person's own body configuration.
- **Fused** — the union of the two.

### 10.2 The leakage investigation

The initial implementation produced a result that was too good to be
plausible. The cause was traced to the keyword rule: the token `robot` matched
not only genuinely relative quantities but also the robot's **own absolute
pose** in the lobby coordinate frame — `robot_base_x`, `robot_head_yaw`,
`cart_quat_w` and their cyclical encodings.

These columns are constant, or near-constant, within a deployment, because the
robot stands in one place. They therefore act as a perfect **location
fingerprint**: a model can read off which lobby it is in and exploit the
different base rates, without learning anything about behaviour. A
distribution-shift check confirmed the diagnosis — the standardised mean
difference between lobbies exceeded 10–20 for these columns, against below 1
for genuine behavioural features.

Two corrections were applied:

- **`quickfix`** — drop all absolute robot and cart pose columns, including
  their `_cos`/`_sin` encodings, from both the relative and skeleton groups.
- **`fullfix`** (adopted) — additionally drop **raw absolute skeleton joint
  x/y/z coordinates**, which are expressed in each lobby's own Kinect camera
  frame and are likewise not comparable across deployments.

What `fullfix` deliberately **retains** is joint **quaternions** and joint
`_cos`/`_sin` encodings. These describe orientation, which is invariant to
where the camera origin happens to sit, and so can transfer.

### 10.3 Orientation pruning and the `fused_refined` set

Within the surviving fused set, every candidate feature was scored on Lobby 1
data along two axes:

- `target_corr_L1` — its correlation with `future_interaction` within Lobby 1;
- `lobby_shift` — a standardised measure of how differently its distribution
  behaves between deployments, used as a proxy for location dependence.

Thirty-three orientation and quaternion-derived features — components of eye,
ear, shoulder, foot, knee, ankle, clavicle, hip and neck orientation — were
simultaneously weak individual predictors (`|corr|` typically below 0.04) and
relatively location-dependent (`lobby_shift` above 0.6). These were dropped,
producing the **`fused_refined`** set of **351 base features**.

This is a targeted exclusion of features that are both uninformative and
location-coupled, not a blanket claim that low-correlation features are
useless in general.

> **Disclosure.** The 0.6 cut-off used here was selected during an earlier
> exploratory stage in which Lobby 2 performance had already been examined.
> This is a genuine methodological limitation and is analysed in full in
> Section 21.1.

### 10.4 Composition of the final feature set

| Feature family | Base features |
|---|---:|
| Joint orientation (cyclical cos/sin) | 188 |
| Joint orientation (quaternion) | 95 |
| Robot/cart-relative geometry | 47 |
| Body motion and speed | 14 |
| Interaction-state and button channels | 4 |
| Other | 3 |
| **Total** | **351** |

**Table 3.** Composition of the `fused_refined` base feature set, grouped by
the naming conventions defined in `features.py`. This is a grouping of names,
not an interpretation of individual feature behaviour.

---

## 11. Temporal Representation

A single frame conveys posture; it does not convey approach. The temporal
stage converts each observation window into a fixed-length vector capturing
level, variability and change.

Let a window contain $T$ frames and let $x_t^{(j)}$ be the value of base
feature $j$ at frame $t$. Three statistics are computed per feature:

**Mean** — the average level over the window:

$$\mu_j = \frac{1}{T}\sum_{t=1}^{T} x_t^{(j)}$$

**Standard deviation** — within-window variability:

$$\sigma_j = \sqrt{\frac{1}{T}\sum_{t=1}^{T}\left(x_t^{(j)} - \mu_j\right)^2}$$

**Delta** — net change across the window:

$$\Delta_j = x_T^{(j)} - x_1^{(j)}$$

Concatenating these for all $J = 351$ base features gives the model input

$$\mathbf{x} = \big[\,\mu_1 \ldots \mu_{351},\; \sigma_1 \ldots \sigma_{351},\;
\Delta_1 \ldots \Delta_{351}\,\big] \in \mathbb{R}^{1053}$$

with column order fixed as all means, then all standard deviations, then all
deltas.

The interpretation of the three parts is direct. The **mean** captures where
the person is and how they are oriented. The **standard deviation**
distinguishes a steady walk from turning or hesitation. The **delta** encodes
the *direction* of change — whether distance to the robot is closing or
opening — which neither of the other two can express. Section 16.1 quantifies
how much each contributes.

### 11.1 Observation windows and track retention

Windows of 0.5, 1.0, 2.0, 3.0 and 4.0 seconds were evaluated. Because a track
must be at least as long as the window to produce any sample at all, longer
windows discard whole tracks:

| Window | Frames | Lobby 1 tracks retained | Lobby 2 tracks retained |
|---|---:|---:|---:|
| 0.5 s | 3 | 90.83 % | 92.57 % |
| 1.0 s | 5 | 86.68 % | 88.54 % |
| 2.0 s | 10 | 77.68 % | 74.98 % |
| 3.0 s | 15 | 67.99 % | 58.03 % |
| 4.0 s | 20 | 57.61 % | 39.71 % |

**Table 4.** Track retention by observation-window length
(`outputs/retention_report.json`).

At 4 seconds more than 60 % of Lobby 2 tracks become unusable. Retention is
reported here rather than omitted, because a model evaluated at a long window
is evaluated on an easier, self-selected subset of longer tracks.

---

## 12. Model Selection and Experimental Setup

### 12.1 Splitting protocol

Splitting is performed at the level of the recording session (`seq_id`), never
by row and never by file-as-person — many Lobby 1 sessions contain several
tracked people. `split.py` asserts zero `seq_id` overlap between partitions.

| Partition | Source | Sessions |
|---|---|---:|
| Train | Lobby 1 | 192 |
| Validation | Lobby 1 | 48 |
| Test (held out) | Lobby 2 | 498 |

**Table 5.** Session-level split (`outputs/splits.json`).

### 12.2 Classifier and hyperparameters

Three classifiers were compared under identical features and splits: Logistic
Regression, Random Forest and XGBoost. The frozen configuration uses XGBoost:

| Parameter | Value |
|---|---|
| `n_estimators` | 100 |
| `max_depth` | 6 |
| `learning_rate` | 0.1 |
| `eval_metric` | `logloss` |
| `random_state` | 42 |
| `scale_pos_weight` | $n_{\text{neg}} / n_{\text{pos}}$ on the training fold (34.2475) |

**Table 6.** Frozen XGBoost hyperparameters
(`outputs/final_frozen_config.json`).

`scale_pos_weight` re-weights the positive class in the gradient computation
in proportion to the class ratio, which is standard practice for imbalanced
boosting and avoids a model that simply predicts the majority class.

### 12.3 Decision-threshold selection

The decision threshold was selected by **five-fold, session-level
cross-validation within Lobby 1 only**, maximising mean positive-class F1:

| Threshold | CV mean F1 | CV std F1 | Mean precision | Mean recall |
|---:|---:|---:|---:|---:|
| 0.1 | 0.3376 | 0.0872 | 0.2337 | 0.6825 |
| 0.2 | 0.3749 | 0.0933 | 0.2845 | 0.6151 |
| 0.3 | 0.3893 | 0.0979 | 0.3177 | 0.5583 |
| **0.4** | **0.3971** | 0.1057 | 0.3507 | 0.5082 |
| 0.5 | 0.3915 | 0.1051 | 0.3790 | 0.4487 |
| 0.6 | 0.3805 | 0.1096 | 0.4101 | 0.3906 |
| 0.7 | 0.3606 | 0.1067 | 0.4550 | 0.3283 |
| 0.8 | 0.3325 | 0.1002 | 0.5339 | 0.2675 |
| 0.9 | 0.2384 | 0.0817 | 0.6376 | 0.1641 |

**Table 7.** Lobby-1-only threshold sweep
(`historical_experiment_archive/results/threshold_sweep_summary.csv`). The
maximum lies at 0.4, which was frozen.

The curve is appropriately flat near its maximum (0.3893 → 0.3971 → 0.3915
across 0.3, 0.4, 0.5), so the choice is not knife-edge. Note that 0.4 is the
**classification probability threshold** and is a completely different
parameter from the 0.6 **orientation-pruning threshold** of Section 10.3; both
are frozen and are documented separately.

### 12.4 The freeze point

After selection, the following were frozen on **2026-10-05**: feature group,
observation window, temporal representation, classifier, all hyperparameters,
the orientation-pruning threshold, the classification threshold, and the
random seed. Only then was Lobby 2 scored.

---

## 13. Evaluation Metrics

Let TP, FP, TN and FN denote the four confusion-matrix cells for the positive
(interaction) class.

**Precision** — the proportion of predicted interactions that were real:

$$\text{Precision} = \frac{TP}{TP + FP}$$

**Recall** — the proportion of real interactions that were caught:

$$\text{Recall} = \frac{TP}{TP + FN}$$

**F1** — their harmonic mean, which is low unless both are reasonable:

$$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}
{\text{Precision} + \text{Recall}}$$

**ROC-AUC** — the area under the curve of true-positive rate against
false-positive rate over all thresholds. It is equal to the probability that a
randomly chosen positive sample is ranked above a randomly chosen negative
one, and is threshold-independent.

**PR-AUC** — the area under the precision-recall curve. Under severe class
imbalance, PR-AUC is far more informative than ROC-AUC, because the false
positives that matter are drowned by the large negative class in the
false-positive rate.

> **Definition used in this project.** PR-AUC is computed as the **trapezoidal
> area under the precision-recall curve**, `sklearn.metrics.auc(recall,
> precision)`. This is what the original experiment scripts computed and what
> the reported value 0.2890 refers to. The alternative estimator
> `average_precision_score` returns **0.2892** on the identical probability
> vector. The difference is a reporting convention, not a difference in model
> behaviour; the trapezoidal definition is used consistently throughout this
> report, the demonstration application and all source scripts.

**Accuracy is deliberately excluded.** At a 4.84 % positive rate the
always-negative predictor scores 95.16 % accuracy while being useless.

### 13.1 Baselines

| Baseline | Lobby 2 F1 | Note |
|---|---:|---|
| Always-negative (majority class) | 0.0000 | 95.16 % accuracy, zero recall |
| Always-positive | 0.0923 | The meaningful floor under this imbalance |
| **Frozen model** | **0.3371** | **≈ 3.65 × the always-positive baseline** |

**Table 8.** Baseline comparison on the held-out Lobby 2 deployment
(`outputs/majority_baseline_results.csv`).

---

## 14. Results and Analysis

### 14.1 The frozen cross-location result

The frozen model was applied to the held-out Lobby 2 deployment exactly once.

| Metric | Value |
|---|---:|
| Positive-class F1 | **0.3371** |
| Precision | 0.3135 |
| Recall | 0.3645 |
| PR-AUC | 0.2890 |
| ROC-AUC | 0.8801 |

**Table 9.** Frozen Lobby 2 evaluation, threshold 0.4, 55,042 windows,
2,664 positive.

| | Predicted: no interaction | Predicted: interaction |
|---|---:|---:|
| **Actual: no interaction** | TN = 50,252 | FP = 2,126 |
| **Actual: interaction** | FN = 1,693 | TP = 971 |

**Table 10.** Confusion matrix on held-out Lobby 2 (total 55,042).

### 14.2 Interpretation

The three headline numbers must be read together, because individually each is
misleading.

**ROC-AUC = 0.8801 is high.** In an environment the model has never seen, it
ranks a randomly chosen interacting person above a randomly chosen
non-interacting one 88 % of the time. The behavioural signal — slowing,
orienting, closing distance — is genuinely shared between the two
deployments and genuinely learnable.

**PR-AUC = 0.2890 against a random baseline of 0.0484** is a 6.0 ×
improvement. Because PR-AUC is the metric that survives contact with severe
imbalance, this confirms the ranking quality is real and not an artefact of
the large negative class inflating ROC-AUC.

**F1 = 0.3371 is moderate.** At the frozen threshold the model recovers about
36 % of true interactions while roughly 69 % of its alarms are false.

The gap between the first figure and the third is the finding. A model can
order candidates well in a new location and still fail to place a good
*cut-off* there, because the probability calibration shifts with the
environment even when the ranking does not. Practically, this argues for using
such a system as a **priority signal** — "these are the three people most
likely to approach" — rather than as a binary trigger, or for performing a
short per-site threshold recalibration at deployment.

### 14.3 Effect of the threshold correction

An earlier reported result used a default threshold of 0.5 that had never been
properly selected. Correcting this by Lobby-1-only CV changed the operating
point:

| Version | Threshold | F1 | Precision | Recall | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier (0.5, never selected) | 0.5 | 0.3275 | 0.3421 | 0.3142 | 50,768 | 1,610 | 1,827 | 837 |
| **Final (0.4, Lobby-1-CV selected)** | **0.4** | **0.3371** | 0.3135 | 0.3645 | 50,252 | 2,126 | 1,693 | 971 |

**Table 11.** Threshold correction
(`outputs/final_lobby2_threshold_comparison.csv`).

PR-AUC (0.2890) and ROC-AUC (0.8801) are threshold-independent and are
unchanged by the correction, as they must be. Only the operating point moves:
134 additional true interactions are caught at the cost of 516 additional
false alarms.

### 14.4 Classifier and feature-group comparison

The initial sweep covered 3 feature groups × 5 window lengths × 3 classifiers
= 45 configurations. At the 0.5 s window:

| Feature group | Classifier | Within-Lobby-1 val F1 | Cross-location F1 | Cross PR-AUC |
|---|---|---:|---:|---:|
| `fused_refined` | Logistic Regression | 0.2516 | 0.2405 | 0.1385 |
| `fused_refined` | Random Forest | 0.3114 | 0.3259 | 0.2587 |
| **`fused_refined`** | **XGBoost** | **0.3836** | 0.3275 | **0.2890** |
| `relative_refined` | XGBoost | 0.2253 | 0.3347 | 0.2411 |
| `skeleton_refined` | XGBoost | 0.3084 | 0.3236 | 0.2450 |
| `skeleton_refined` | Random Forest | 0.2228 | 0.3241 | 0.2221 |

**Table 12.** Selected configurations from the 45-model grid at the 0.5 s
window (`outputs/full45_pivot_table.csv`). Cross-location figures here use
threshold 0.5, the grid default.

XGBoost dominates the linear and bagged alternatives on both within-location
F1 and cross-location PR-AUC, which is expected: the feature space is
high-dimensional, sparse in useful signal, and contains strong non-linear
interactions between distance, orientation and motion that a linear model
cannot express.

**An important caveat on this table.** In this early, uncontrolled sweep,
`relative_refined` posts the highest cross-location F1 (0.3347 against 0.3275).
The final feature-group choice was *not* made from this column — it was made
by the separate Lobby-1-only CV protocol of Section 12, which selects
`fused_refined` with a CV mean F1 of 0.3915 (std 0.094). Choosing
`relative_refined` because it won on the cross-location column would have been
exactly the selection-bias error this project is otherwise careful to avoid.
`fused_refined` also carries by far the best cross-location PR-AUC (0.2890 vs
0.2411), the metric that matters most under this imbalance.

### 14.5 Observation-window comparison

| Window | Within-Lobby-1 val F1 | Cross-location F1 | Cross PR-AUC |
|---|---:|---:|---:|
| **0.5 s** | **0.3836** | **0.3275** | **0.2890** |
| 1.0 s | 0.3764 | 0.2829 | 0.2731 |
| 2.0 s | 0.3213 | 0.2371 | 0.2234 |
| 3.0 s | 0.1933 | 0.1036 | 0.0961 |
| 4.0 s | 0.2537 | 0.0035 | 0.0392 |

**Table 13.** `fused_refined` + XGBoost across observation windows.

Performance degrades monotonically with window length, and collapses entirely
at 4 seconds. Two mechanisms are at work and should not be conflated. First,
**track retention** (Table 4): at 4 s only 39.71 % of Lobby 2 tracks survive,
so the evaluation set is both smaller and biased toward unusually long tracks.
Second, **signal dilution**: the anticipatory cue is a brief event near the
moment of approach, and averaging it over four seconds blends it into
surrounding non-approach behaviour. The 0.5 s window both retains the most
data and localises the cue best, and so was selected.

---

## 15. Cross-Location Generalization Analysis

The quantity this project set out to measure is the drop from within-location
to cross-location performance for the frozen configuration.

| Setting | F1 | PR-AUC |
|---|---:|---:|
| Within-location (Lobby 1 validation) | 0.3836 | 0.4003 |
| Cross-location (Lobby 2 held out) | 0.3275 | 0.2890 |
| **Relative degradation** | **−14.6 %** | **−27.8 %** |

**Table 14.** Within- versus cross-location performance for
`fused_refined` / 0.5 s / XGBoost at the common threshold of 0.5, so that the
two columns are directly comparable.

Three observations follow.

**The signal transfers, but imperfectly.** A 14.6 % relative drop in F1 and a
27.8 % drop in PR-AUC is a substantial but not catastrophic degradation. The
model has not simply memorised Lobby 1.

**PR-AUC degrades roughly twice as much as F1.** This is informative: PR-AUC
summarises ranking quality across all operating points, so its larger drop
indicates that the ordering of borderline cases, not merely the position of
one threshold, is affected by the environment change.

**The degradation would have been far larger without the leakage removal.**
The pre-fix pipeline produced inflated within-location scores driven by
absolute pose channels that are perfectly predictive inside one lobby and
meaningless outside it. Removing them lowered the headline numbers and made
them trustworthy. The honest cross-location figure is the lower one.

### 15.1 Which representation choices carry the transfer

Combining the ablations, the parts of the design that matter most for
*transfer* specifically are, in order:

1. **Removing absolute pose and raw joint coordinates** — without this, the
   cross-location result is not measuring behaviour at all.
2. **The delta term** — the largest single contributor among the temporal
   statistics (Section 16.1), because direction of motion relative to the
   robot is a behavioural quantity that does not depend on room geometry.
3. **The short window** — localising the cue rather than averaging it away.
4. **Fusing skeleton with relative geometry** — neither family alone matches
   the fused set on cross-location PR-AUC.

---

## 16. Ablation Studies

### 16.1 Temporal-representation ablation

Identical feature set, window, classifier and split; threshold held at 0.5
throughout so that the effect of temporal aggregation is isolated from the
later threshold correction.

| Temporal representation | Features | Within F1 | Cross F1 | Cross PR-AUC |
|---|---:|---:|---:|---:|
| Mean only | 351 | 0.3459 | 0.2878 | 0.2315 |
| Mean + Std | 702 | 0.3427 | 0.2922 | 0.2603 |
| **Mean + Std + Delta (frozen)** | **1,053** | **0.3836** | **0.3275** | **0.2890** |

**Table 15.** Temporal-representation ablation
(`outputs/temporal_ablation_3way.csv`).

The progression is informative. Adding the **standard deviation** improves
cross-location PR-AUC appreciably (0.2315 → 0.2603) while leaving within-
location F1 essentially unchanged (0.3459 → 0.3427) — variability within the
window is a *transferable* cue more than a locally discriminative one. Adding
the **delta** then improves everything at once (cross F1 0.2922 → 0.3275, cross
PR-AUC 0.2603 → 0.2890).

This matches the physical reading. The mean says where someone is; the
standard deviation says whether they are steady; only the delta says whether
they are *closing on the robot or moving away*, and that distinction is both
the strongest anticipatory cue and the one least dependent on which room the
person is in.

### 16.2 Orientation-pruning threshold sweep

| Pruning threshold | Features retained | XGBoost within-val F1 | XGBoost cross-test F1 |
|---|---:|---:|---:|
| > 0.4 dropped (82 features) | 302 | 0.3483 | 0.2747 |
| **> 0.6 dropped (33 features)** | **351** | 0.3405 | 0.2845 |
| > 0.8 dropped (10 features) | 374 | 0.3166 | 0.2835 |

**Table 16.** Orientation-pruning sweep
(`outputs/pruning_threshold_sweep.csv`).

The three settings are close, and the 0.6 setting is not a decisive winner on
within-location F1 (0.3405 against 0.3483 at the 0.4 setting). The
corresponding Lobby-1-only CV check over nearby candidates (0.0 / 0.4 / 0.8)
gives CV mean F1 of 0.3822 / 0.3835 / 0.3798 — likewise closely comparable.
Section 21.1 states plainly what this does and does not establish, and
Section 21.2 reports a dedicated ten-threshold, five-seed, leakage-controlled
re-run of this decision.

### 16.3 Feature-group ablation

Covered in Table 12. Summarising by cross-location PR-AUC at the 0.5 s window
with XGBoost: `fused_refined` 0.2890 > `skeleton_refined` 0.2450 >
`relative_refined` 0.2411. Fusing the two families is worth roughly 18 % in
cross-location PR-AUC over the better single family.

---

## 17. Robustness Analysis

### 17.1 Five-seed robustness

| Seed | CV mean F1 | CV std F1 | Mean precision | Mean recall |
|---:|---:|---:|---:|---:|
| 42 (frozen model's seed) | 0.3971 | 0.0945 | 0.3507 | 0.5082 |
| 123 | 0.3971 | 0.0880 | 0.3432 | 0.5247 |
| 2024 | 0.4200 | 0.0900 | 0.3457 | 0.5568 |
| 3407 | 0.3948 | 0.0389 | 0.3798 | 0.4595 |
| 9999 | 0.3824 | 0.0820 | 0.3425 | 0.4420 |
| **Across seeds** | **0.3983 ± 0.0122** | | | |

**Table 17.** Five-seed robustness check
(`outputs/seed_robustness_results_p04.csv`).

> **This check was performed on Lobby 1 cross-validation, not on Lobby 2.**
> It establishes that the *Lobby-1 selection procedure* is stable under
> reseeding. It does **not** mean the Lobby 2 evaluation was repeated five
> times. Lobby 2 was scored exactly once, with the single seed-42 frozen
> model. The same check at the earlier threshold of 0.5 gives 0.3935 ± 0.0147,
> so stability holds at both operating points.

### 17.2 Leakage and split integrity

- Splitting is by `seq_id`, with a programmatic assertion of zero overlap.
- Lobby 2 contributes no training or validation data of any kind.
- A duplicate-row investigation was carried out and explained during
  verification.
- The evaluation is **location-held-out but not subject-disjoint**. PAR-D
  provides no reliable persistent person identifier across sessions, so the
  same individual could in principle appear in both deployments. This is a
  genuine residual limitation and is listed in Section 21.

### 17.3 Failure-case analysis

Eight real cases were extracted and examined. Two are representative of the
model's actual failure mode:

- A **false positive** at $p = 0.40011$: a person 2.8–3.9 m from the robot
  with no slow-approach signal. The probability clears the 0.4 cut-off by
  0.00011 — a genuinely ambiguous case sitting on the boundary, not a
  confident error.
- A **false negative** at $p = 0.39999953$: a person already close (1.65 m)
  with a mild slow-walking signal. The full-precision probability is
  $5 \times 10^{-7}$ *below* the threshold, so the negative prediction is
  correct under the $p \ge 0.4$ rule even though it is wrong about the person.

Cases of this kind are not model failures in any interesting sense; they are
threshold failures. They are direct evidence for the Section 14.2 argument
that the binary cut-off, rather than the underlying ranking, is the fragile
component under location transfer.

---

## 18. Computational Performance

| Stage | Mean (ms) | Std (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|
| Feature preparation | 0.0517 | 0.0191 | 0.0386 | 0.2339 |
| XGBoost `predict_proba` | 0.2199 | 0.0861 | 0.1448 | 0.8238 |
| **Total model-compute inference** | **0.2716** | 0.0978 | 0.1854 | 0.9701 |

**Table 18.** Historical inference benchmark, 500 repetitions
(`outputs/inference_latency_results.json`). Measured on Linux, 13th Gen Intel
Core i5-13450HX, Python 3.10.12, scikit-learn 1.7.2, XGBoost 3.2.0,
single-threaded `predict_proba`.

> **Scope of this measurement.** These figures are a **model-compute
> benchmark only**. They exclude camera capture, skeleton extraction, stream
> synchronisation, network transport, robot control and actuation. They are
> **not** an end-to-end robot system latency, and must not be read as one. No
> physical robot was involved in producing them.

Within that scope the conclusion is straightforward: at 0.27 ms per window the
model's own computation is negligible relative to a 5 Hz (200 ms) sensing
cadence, and would not be the bottleneck in a real system. Latency was
measured on a single development machine; cross-hardware validation was not
performed.

---

## 19. Demonstration Application

An interactive demonstration accompanies this report
(`demo/`, built with Streamlit). It is a **read-only consumer** of the frozen
artifacts: it loads the frozen model, replays real held-out Lobby 2 samples
through it, and recomputes every reported metric rather than restating stored
values.

| Panel | Function |
|---|---|
| Overview | Objective, dataset, model and feature interface, cross-location protocol |
| Sample prediction | Select a real Lobby 2 sample by outcome type or at random; shows probability, predicted class, ground truth, correctness, confusion cell, and a live-versus-frozen probability comparison |
| Prediction explanation | How a 0.5 s window becomes 351 × 3 = 1,053 inputs; feature families; searchable table of all 1,053 input values; frozen-model feature importance |
| Aggregate evaluation | Five headline metrics and the confusion matrix over all 55,042 held-out samples, each compared live against the frozen reference |
| Visualizations | Probability distribution by true class, PR and ROC curves, actual-versus-predicted class distribution, confusion matrix |
| Limitations | The pruning-threshold disclosure, reproduction scope, and what the demonstration does not claim |

**Table 19.** Demonstration application panels.

Two design decisions are worth recording. First, the positive-class column of
`predict_proba` is resolved from `model.classes_` rather than assumed to be
index 1, and the feature matrix is indexed using the model's own stored
`feature_cols` list rather than a reconstructed ordering. Second, aggregate
metrics are computed over all 55,042 Lobby 2 rows, while the sample panel uses
a 1,200-row bundle stratified equally across TP/TN/FP/FN so every outcome type
can be demonstrated — a bundle that is deliberately unrepresentative of the
true class balance and is therefore never used for aggregate reporting. The
application states this distinction on both panels.

A 58-check verification suite (`demo/test_demo.py`) covers model loading,
feature-interface validation, positive-class resolution, threshold behaviour
at the 0.4 boundary, confusion-cell assignment, all five aggregate metrics and
all four confusion cells against the frozen reference, live-versus-frozen
probability agreement, and SHA-256 integrity of six protected research
artifacts before and after the run. All 58 checks pass.

---

## 20. Discussion

### 20.1 What the result means

The central empirical claim of this project is narrow and defensible: **a
model trained on human movement and human–robot relative geometry in one lobby
retains substantial ranking performance in a second, physically distinct lobby
(ROC-AUC 0.8801, PR-AUC 0.2890 against a 0.0484 base rate), but loses
considerably more of its thresholded decision quality (F1 0.3371).**

This is not a statement that anticipatory interaction prediction transfers
"well" or "poorly" in the abstract. It is a statement that *the two things
transfer differently*, and the difference has a design consequence.

### 20.2 Why the decision rule transfers worse than the ranking

A threshold is a statement about absolute probability, and absolute
probability depends on base rates and feature distributions that shift between
environments. The Lobby 1 positive rate is 2.85 %; Lobby 2's is 4.84 %. A
threshold tuned where positives are rarer will sit in the wrong place where
they are more common, even if the model's relative ordering of individuals is
unchanged. The failure cases in Section 17.3, which sit within $10^{-4}$ of the
cut-off, are the visible edge of this effect.

### 20.3 Practical implication

For a deployed social robot, three options follow directly:

1. **Use the model as a ranking signal.** "Attend to the most likely
   approacher" requires no absolute calibration and exploits the part of the
   model that transfers best.
2. **Recalibrate the threshold per site.** A short unlabelled or weakly
   labelled calibration period at each new deployment would recover much of
   the gap, at far lower cost than full retraining.
3. **Accept asymmetric error costs.** Preparing for an interaction that does
   not happen is cheap; missing one is not. An operating point favouring
   recall over precision is defensible for this application, and the threshold
   sweep in Table 7 quantifies the exchange rate.

### 20.4 Why the absolute F1 is moderate, and why that is acceptable

An F1 of 0.3371 sounds weak until it is placed against the correct baseline.
Under a 4.84 % positive rate, the always-positive classifier — the meaningful
floor — scores 0.0923. The model is 3.65 × that. The majority-class
classifier, which many reports would quietly credit with 95 % accuracy, scores
exactly zero. The task is genuinely hard: most people who walk past a robot in
a lobby do not interact with it, and the behavioural difference in the half
second before approach is subtle.

---

## 21. Limitations and Threats to Validity

### 21.1 The orientation-pruning threshold was selected with Lobby 2 visible

**This is the most important limitation in the project and it is stated
without qualification.**

The orientation-pruning threshold of **0.6**, which determines which 351 of
the original 384 features are retained, was selected during an earlier
exploratory stage **after Lobby 2 cross-location performance had already been
examined**. A held-out test location therefore influenced a feature-selection
decision.

When this was identified, the entire selection protocol was re-run using Lobby
1 only. That correction re-selected the feature group, the observation window,
the classifier and the classification threshold under a clean Lobby-1-only
protocol, and it checked the pruning threshold against nearby candidates (0.0,
0.4, 0.8), which scored 0.3822 / 0.3835 / 0.3798 in Lobby-1-only CV.

**However, the correction does not fully repair the original decision.** The
surviving Lobby-1-only records test the *neighbours* of 0.6, not 0.6 itself.
No surviving record independently re-selects 0.6 using Lobby 1 alone. The
value was carried forward from the earlier, Lobby-2-informed sweep and frozen.

**Three statements follow, and the project makes all three:**

1. It would be **incorrect** to claim that Lobby 2 was never examined during
   model selection. Lobby 2 was examined twice: once during the earlier
   exploratory stage, and once for the final evaluation after freezing.
2. The surviving Lobby-1-only records do **not** establish that 0.6 was
   independently selected using Lobby 1. (A dedicated leakage-controlled
   experiment addressing exactly this point is reported in Section 21.2; it
   supplies corroborating evidence but does not remove the bias.)
3. The Lobby 2 figures should therefore be read as a **plausible but slightly
   optimistic** estimate of true cross-location performance, not as a fully
   clean held-out generalization result.

**How much does this inflate the result?** The sweep in Table 16 provides a
bound on the order of the effect: the three pruning settings differ by about
0.01 in cross-location F1 (0.2747 / 0.2845 / 0.2835). The leaked decision
therefore plausibly accounts for roughly one point of F1 — material at this
scale, but not the difference between a transferable model and a
non-transferable one. The ROC-AUC and PR-AUC conclusions are not overturned by
an effect of that size.

Every other decision in the frozen configuration — feature group, observation
window, classifier, hyperparameters, decision threshold, seed — is documented
as having been made on Lobby 1 only.

### 21.2 Lobby-1-Only Pruning Threshold Selection and Selection-Bias Investigation

To quantify how much the Section 21.1 limitation actually matters, the
orientation-pruning decision was re-run under a protocol that reads no Lobby 2
label, prediction or evaluation metric. This is a **separate experiment**
(Phase 8), not a revision of the frozen result.

#### 21.2.1 The original exploratory selection

The threshold 0.6 was chosen during an earlier exploratory stage **after Lobby
2 cross-location F1 had been examined**. That is the bias described in
Section 21.1, and it remains a fact about the project's history.

#### 21.2.2 A structural caveat that cannot be engineered away

`lobby_shift` is defined in the project's own records as *the standardized
mean difference of each feature's distribution between Lobby 1 and Lobby 2*.
The pruning **criterion** is therefore computed from Lobby 2 data by
construction and cannot be made Lobby-1-only by any re-run. What Phase 8
controls is the **threshold value** applied to that statistic — the decision
that was originally made by inspecting Lobby 2 F1.

| | Original procedure | Phase 8 procedure |
|---|---|---|
| Statistic thresholded | `lobby_shift` (L1-vs-L2 covariates) | `lobby_shift` (L1-vs-L2 covariates) |
| How the value was chosen | **Lobby 2 labels and F1** | **Lobby 1 labels and F1 only** |

This is a strictly weaker use of Lobby 2 — unlabelled covariate distributions,
no labels, no predictions, no metrics — not an absence of it.

#### 21.2.3 Protocol

A selection rule was fixed **before any result was inspected**: the threshold
maximising mean positive-class F1 across 5-fold session-level cross-validation
within Lobby 1 at decision probability 0.5, seed 42 — identical to the
project's historical pruning-CV protocol. Ten thresholds (0.2 to 1.0, plus no
pruning) were evaluated over five seeds (42, 123, 2024, 3407, 9999), giving
**250 fits**; all 250 succeeded.

Before any model was fitted, the rebuilt Lobby 1 feature windows were compared
against the cached windows the frozen pipeline actually used: 52,587 rows,
identical labels, and a **maximum absolute difference of 0.0 across the 1,053
frozen columns** — a bit-identical reconstruction. The sweep is therefore
directly comparable to the frozen configuration.

#### 21.2.4 Five-seed results

| Threshold | Base features | Mean CV F1 @ p=0.5 | SD | Mean CV F1 @ p=0.4 |
|---|---:|---:|---:|---:|
| 0.5 | 340 | **0.3896** | 0.0877 | 0.3910 |
| **0.6 (frozen)** | **351** | **0.3880** | 0.0885 | **0.3925** |
| 1.0 | 379 | 0.3870 | 0.0838 | 0.3887 |
| 0.7 | 367 | 0.3860 | 0.0874 | 0.3872 |
| 0.4 | 302 | 0.3842 | 0.0873 | 0.3862 |
| 0.8 | 374 | 0.3840 | 0.0894 | 0.3864 |
| none | 384 | 0.3830 | 0.0834 | 0.3883 |
| 0.9 | 376 | 0.3814 | 0.0855 | 0.3853 |
| 0.3 | 254 | 0.3231 | 0.0795 | 0.3234 |
| 0.2 | 190 | 0.3007 | 0.0776 | 0.2923 |

**Table 21.1.** Lobby-1-only pruning sweep, 25 seed × fold cells per
threshold, recomputed independently from the raw per-fold records.

On the pre-registered selector, 0.6 ranks **2nd of 10**, behind 0.5 by 0.0016.
At the **frozen operating point** (p = 0.4, the project's actual decision
threshold) 0.6 ranks **1st of 10**.

#### 21.2.5 Statistical interpretation

Paired comparisons against 0.6 on the same 25 (seed, fold) cells, using a
paired *t*-test and a Wilcoxon signed-rank test with Holm-Bonferroni
correction across the nine comparisons:

| Threshold | Mean diff vs 0.6 | 95 % CI | Cohen's *d*_z | *p* Holm (t) | Significant |
|---|---:|---|---:|---:|---|
| 0.5 | +0.0016 | [−0.0053, +0.0085] | 0.10 | 1.000 | no |
| 1.0 | −0.0010 | [−0.0110, +0.0091] | −0.04 | 1.000 | no |
| 0.7 | −0.0020 | [−0.0102, +0.0062] | −0.10 | 1.000 | no |
| 0.4 | −0.0038 | [−0.0139, +0.0064] | −0.15 | 1.000 | no |
| 0.8 | −0.0040 | [−0.0143, +0.0063] | −0.16 | 1.000 | no |
| none | −0.0050 | [−0.0170, +0.0069] | −0.17 | 1.000 | no |
| 0.9 | −0.0066 | [−0.0150, +0.0018] | −0.33 | 0.818 | no |
| 0.3 | −0.0649 | [−0.0894, −0.0403] | −1.09 | **0.0001** | **yes** |
| 0.2 | −0.0873 | [−0.1050, −0.0696] | −2.04 | **<0.0001** | **yes** |

**Table 21.2.** Every confidence interval for thresholds 0.4 and above crosses
zero. Only aggressive pruning differs from 0.6, and it is worse.

Three further observations constrain what can be claimed:

- **The noise dwarfs the differences.** Mean within-seed fold-to-fold SD is
  0.0874, against a spread of 0.0036 across the top four thresholds — a ratio
  of **24.4×**.
- **The argmax is unstable.** Three different thresholds win across the five
  seeds (0.5, 0.4, 0.8); Kendall's *W* = 0.5985. The stable part of the ranking
  is that 0.2 and 0.3 are always last, not which threshold is first.
- **Single-seed rankings mislead.** On seed 42 alone, 0.6 ranked 4th; adding
  four seeds moved it to 2nd.

#### 21.2.6 Conclusion of the investigation

The evidence supports: **threshold 0.6 is consistently competitive with the
best Lobby-1-only alternatives, and the thresholds from 0.4 upward are
statistically and practically indistinguishable on the available Lobby 1
data.**

Specifically, 0.6 is never significantly worse than any alternative, is
significantly better than aggressive pruning, and is the top-ranked threshold
at the frozen operating point. It was, however, **not the argmax** of the
pre-registered rule — a strict argmax-on-seed-42 rule would have selected 0.5,
by a margin 24 times smaller than the fold-to-fold noise.

Because no alternative is supported, **no new experimental candidate was
created and no further Lobby 2 evaluation was run.** Spending a third scored
pass over the held-out location to chase a difference indistinguishable from
zero would be precisely the test-set consumption this investigation exists to
guard against. The evaluation script is preserved so the pass can be run
deliberately if wanted.

#### 21.2.7 What this does not establish

**The historical selection bias is not eliminated.** The frozen Candidate B
model was trained under the original, Lobby-2-informed procedure, and nothing
in Phase 8 changes how that value was chosen. Phase 8 shows only that the
value chosen *happens to be defensible* on Lobby 1 evidence. Section 21.1
stands unmodified, and the Lobby 2 figures remain a plausible but slightly
optimistic estimate.

Full methodology, raw per-fold records, per-seed results, statistical outputs,
figures and execution logs are archived in
`historical_experiment_archive/phase8_lobby1_only_pruning_sweep/`.

### 21.3 Reproduction scope

The Phase 3 frozen evaluation reproduced predictions **from cached
1,053-dimensional feature inputs**. It was **not** a complete raw-data-to-
prediction reconstruction: the temporal-window feature-building stage was not
re-executed from the raw dataset.

Within that scope the reproduction was exact for every reported metric and for
every confusion-matrix cell. The per-row probabilities differed from the
frozen predictions by at most approximately **2.976 × 10⁻⁸** in the original
Phase 3 environment, and by at most **6.42 × 10⁻⁸** when re-run in the
demonstration environment with a newer XGBoost build. All thresholded
decisions were identical in both cases.

**This is floating-point-level agreement. It is not a bit-for-bit identical
reproduction, and it is not described as one anywhere in this project.**

### 21.4 Other limitations

| # | Limitation |
|---|---|
| 1 | **Two deployments only.** Generalization to a third, more different site is not demonstrated. Two lobbies establish that transfer is possible, not that it is general. |
| 2 | **Same robot platform.** Both deployments use Shutter, so robot-identity effects cannot be separated from location effects. |
| 3 | **Not subject-disjoint.** PAR-D has no reliable persistent person identifier, so the same individual could appear in both lobbies. The split is location-held-out, not person-held-out. |
| 4 | **Proxy label.** `future_interaction` is an observable annotation, not a measurement of psychological intent. |
| 5 | **Short window.** The 0.5 s window was selected partly on retention grounds; longer-horizon anticipation was not achievable with this data. |
| 6 | **Severe imbalance.** A 4.84 % positive rate bounds achievable precision at any useful recall. |
| 7 | **No recurrent-model benchmark.** A GRU/LSTM comparison was not completed within this project's scope. |
| 8 | **Single-machine timing.** Latency was benchmarked on one development machine, and measures model compute only. |
| 9 | **No physical deployment.** No robot was controlled, and no real-time sensing was used, at any point in this project. |
| 10 | **Live scripts point at the superseded configuration.** The repository's `evaluate.py` / `run_all.py` implement the earlier mean-only pipeline. The frozen configuration is reproduced by `run_frozen_evaluation.py` instead. |

**Table 20.** Residual limitations.

### 21.5 Model provenance — resolved

An earlier review flagged a provenance gap: two candidate model files existed
(`outputs/models/…` and `outputs/models_full45/…`) and documentation had named
the former while the prediction script referenced the latter. This has since
been **resolved**. The model behind the frozen evaluation was identified as
**Candidate B**, `outputs/models_full45/fused_refined_0.5s_XGBoost.joblib`,
and confirmed by reproducing the frozen predictions from it. Its SHA-256
digest begins `18b722f0` and is verified unchanged by the demonstration test
suite. The gap is closed; it is recorded here because the earlier review
raised it.

---

## 22. Conclusion

This project asked whether a model trained on human movement and human–robot
relative-position information in one physical environment can predict upcoming
human–robot interaction in a different one. Using the two-lobby PAR-D dataset,
training confined to Lobby 1, and a single scored pass over held-out Lobby 2
after freezing every decision, the answer is a qualified yes with a specific
and useful shape.

The frozen XGBoost model — 351 base features, 0.5 s observation window,
mean + std + delta temporal aggregation, 1,053 inputs, decision threshold 0.4
— achieves a positive-class F1 of **0.3371**, precision **0.3135**, recall
**0.3645**, PR-AUC **0.2890** and ROC-AUC **0.8801** over 55,042 held-out
Lobby 2 windows, against an always-positive baseline F1 of 0.0923.

The principal findings are:

1. **Anticipatory signal transfers across deployments.** ROC-AUC of 0.8801 and
   a 6.0 × PR-AUC improvement over the base rate, in an environment never seen
   during training, establish that the learned behaviour is not lobby-specific
   memorisation.
2. **Ranking transfers better than decision.** The gap between ROC-AUC 0.8801
   and F1 0.3371 shows that a threshold calibrated in one location does not
   transfer cleanly. This is the project's most practically useful result, and
   it argues for ranking-based or per-site-recalibrated deployment.
3. **Representation choices matter more than model choice.** Removing absolute
   pose channels, adding the delta term, and keeping the window short each
   contributed more to transferable performance than any hyperparameter.
4. **Longer windows hurt twice.** They dilute a brief anticipatory cue and
   discard most tracks; at 4 s only 39.71 % of Lobby 2 tracks survive.

The project also records a methodological limitation openly: the
orientation-pruning threshold was selected with Lobby 2 visible, so the
reported figures are a plausible but slightly optimistic estimate of clean
cross-location performance, with the pruning sweep bounding the likely
inflation at roughly one F1 point.

A leakage-controlled re-run of that one decision (Section 21.2) adds
corroborating evidence: across ten thresholds and five seeds, using Lobby 1
alone, threshold 0.6 is never significantly worse than any alternative, is
significantly better than aggressive pruning, and ranks first at the frozen
operating point. It was not the argmax of the pre-registered rule, but the
margin is 24 times smaller than the fold-to-fold noise and three different
thresholds win across the five seeds. This supports the frozen choice as
defensible; it does **not** eliminate the historical selection bias, and the
report does not claim that it does.

---

## 23. Future Work

1. **A third deployment site.** Two lobbies demonstrate that transfer is
   possible; a third, more dissimilar environment would begin to establish how
   general it is.
2. **A second robot platform.** Collecting data behind a different robot would
   separate robot-identity effects from location effects, which the current
   design confounds.
3. **Per-site threshold recalibration.** Given the ranking-versus-decision
   dissociation, a short calibration procedure at each new site is the
   highest-value next experiment, and the cheapest.
4. **Recurrent and temporal-convolutional baselines.** A GRU/LSTM comparison
   under the identical cross-location protocol would test whether learned
   temporal encoding beats hand-designed mean/std/delta aggregation.
5. **Subject-disjoint evaluation.** Reliable persistent person identification
   would allow a split that is person-held-out as well as location-held-out.
6. **A pruning criterion that does not use Lobby 2 at all.** The
   leakage-controlled re-run in Section 21.2 has now been carried out, and it
   found threshold 0.6 competitive with every alternative. It could not
   address the deeper issue: `lobby_shift` is itself a between-lobby
   statistic. A criterion built only from Lobby 1 — target correlation,
   within-lobby stability, or a cross-session shift measure computed inside
   Lobby 1 — would allow feature pruning with no Lobby 2 involvement of any
   kind.
7. **Longer-horizon or multi-window fusion.** Combining several short windows
   may recover anticipatory signal that a single long window destroys.
8. **Cross-hardware latency benchmarking** on representative on-robot compute,
   and an end-to-end latency measurement including sensing and actuation.

---

## 24. References

1. Thompson, S., Li, A., Lee, J., Sun, Y., Han, J., Pandey, A., and
   Vázquez, M. **PAR-D: People Approaching Robots Database.** *Proceedings of
   the 26th International Conference on Multimodal Interaction (ICMI)*, 2024.
   Dataset: Yale Dataverse, `dataverse.yale.edu/dataverse/par-d`.

2. Bohus, D., and Horvitz, E. **Models for Multiparty Engagement in
   Open-World Dialog.** *Proceedings of the SIGDIAL 2009 Conference*, pp.
   225–234, 2009. `aclanthology.org/W09-3933`.

3. Abbate, G., Giusti, A., Paolillo, A., Gromov, B., Gambardella, L., and
   Rizzoli, A. **Self-Supervised Prediction of the Intention to Interact with
   a Service Robot.** *Robotics and Autonomous Systems*, 2024.
   `arXiv:2309.07477`.

4. Duarte, N. F., Raković, M., Tasevski, J., Coco, M. I., Billard, A., and
   Santos-Victor, J. **Action Anticipation: Reading the Intentions of Humans
   and Robots.** *IEEE Robotics and Automation Letters*, vol. 3, no. 4, pp.
   4132–4139, 2018. DOI: `10.1109/LRA.2018.2861569`. Preprint:
   `arXiv:1802.02788`.

5. Yang, J., et al. **Gated Multimodal Fusion with Contrastive Learning for
   Turn-Taking Prediction in Human-Robot Dialogue.** *IEEE International
   Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 2022.
   DOI: `10.1109/ICASSP43922.2022.9747056`.

6. Rasouli, A., Kotseruba, I., Kunic, T., and Tsotsos, J. K. **PIE: A
   Large-Scale Dataset and Models for Pedestrian Intention Estimation and
   Trajectory Prediction.** *IEEE/CVF International Conference on Computer
   Vision (ICCV)*, pp. 6262–6271, 2019.

7. Chen, T., and Guestrin, C. **XGBoost: A Scalable Tree Boosting System.**
   *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
   Discovery and Data Mining*, pp. 785–794, 2016. DOI:
   `10.1145/2939672.2939785`.

8. Pedregosa, F., et al. **Scikit-learn: Machine Learning in Python.**
   *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

9. Davis, J., and Goadrich, M. **The Relationship Between Precision-Recall and
   ROC Curves.** *Proceedings of the 23rd International Conference on Machine
   Learning (ICML)*, pp. 233–240, 2006. DOI: `10.1145/1143844.1143874`.

10. Saito, T., and Rehmsmeier, M. **The Precision-Recall Plot Is More
    Informative than the ROC Plot When Evaluating Binary Classifiers on
    Imbalanced Datasets.** *PLOS ONE*, vol. 10, no. 3, e0118432, 2015. DOI:
    `10.1371/journal.pone.0118432`.

> **Note on citation integrity.** An entry appearing in an earlier progress
> deck as "Lorenzo-Louis et al. (arXiv, Sept 2026)" could not be located in
> two independent verification passes — no matching author, title or venue was
> found. It has been **removed** from this reference list rather than carried
> forward unverified. No reference above is included unless its bibliographic
> details were checked.

---

## 25. Appendix

### Appendix A — Frozen configuration (verbatim)

| Parameter | Frozen value |
|---|---|
| Dataset | PAR-D / Shutter Interaction Dataset |
| Protocol | Lobby 1 train + validation; Lobby 2 held out, scored once |
| Target | `future_interaction` |
| Feature group | `fused_refined` |
| Base features | 351 |
| Observation window | 0.5 s |
| Temporal representation | mean + std + delta → 1,053 features |
| Classifier | XGBoost |
| `n_estimators` | 100 |
| `max_depth` | 6 |
| `learning_rate` | 0.1 |
| `eval_metric` | `logloss` |
| `random_state` | 42 |
| `scale_pos_weight` | 34.2475 (train-fold $n_{neg}/n_{pos}$) |
| Orientation-pruning threshold | 0.6 |
| Classification threshold | 0.4 |
| Frozen on | 2026-10-05 |

**Table A1.** Frozen configuration, from `outputs/final_frozen_config.json`.

### Appendix B — Key file locations

| Artifact | Path |
|---|---|
| Frozen model (Candidate B) | `outputs/models_full45/fused_refined_0.5s_XGBoost.joblib` |
| Frozen configuration | `outputs/final_frozen_config.json` |
| Frozen predictions | `outputs/lobby2_test_predictions.csv` |
| Reconstructed feature list | `historical_experiment_archive/phase2_feature_recovery/fused_refined_reconstructed.json` |
| Lobby 2 cached evaluation set | `historical_experiment_archive/cached_data/lobby2_test_fused_refined_0.5s.parquet` |
| Frozen-evaluation script | `run_frozen_evaluation.py` |
| Phase 3 outputs | `historical_experiment_archive/phase3_frozen_evaluation/` |
| Demonstration application | `demo/` |
| This report | `FINAL_REPORT/` |

**Table B1.** Key artifact locations.

### Appendix C — Reproducing the frozen evaluation

From the project root, in Windows PowerShell:

```
.\.venv\Scripts\python.exe run_frozen_evaluation.py
```

The script loads the frozen model and the Phase 2 reconstructed feature list,
builds the expected 1,053-column interface and cross-checks it against the
model's own stored `feature_cols`, scores the cached Lobby 2 parquet, and
compares every metric against the frozen reference, reporting the raw
difference whatever the outcome.

To run the demonstration application:

```
cd demo; .\.venv-demo\Scripts\python.exe -m streamlit run app.py
```

To run the demonstration verification suite:

```
cd demo; .\.venv-demo\Scripts\python.exe test_demo.py
```

### Appendix D — Integrity digests

| File | SHA-256 (first 16 hex characters) |
|---|---|
| `fused_refined_0.5s_XGBoost.joblib` | `18b722f0a4a877f6…` |
| `lobby2_test_predictions.csv` | `ac1f001871f58abf…` |
| `final_frozen_config.json` | `1cc657b11f56e39e…` |
| `fused_refined_reconstructed.json` | `4db4e3009facd20d…` |
| `run_frozen_evaluation_predictions.csv` | `7044820944041b25…` |
| `lobby2_test_fused_refined_0.5s.parquet` | `1b6bdb92924fd7ad…` |

**Table D1.** Integrity digests, verified unchanged before and after the
demonstration test run.

### Appendix E — Software environments

| Environment | Purpose | Key versions |
|---|---|---|
| Original research (Phase 3) | Frozen evaluation as originally reproduced | Python 3.10.12, scikit-learn 1.7.2, XGBoost 3.2.0, pandas 2.3.3, numpy 2.2.6 |
| Project `.venv` | Windows research environment | Python 3.14.6, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.0 |
| `demo/.venv-demo` | Isolated demonstration environment | Python 3.13.13, Streamlit 1.67.0, scikit-learn 1.9.1, XGBoost 3.4.1, Plotly 7.1.0 |

**Table E1.** Software environments. The frozen metrics and confusion matrix
reproduce exactly in all three; per-row probabilities agree to within
6.42 × 10⁻⁸.
