"""
Source text of the IEEE paper. Single source of truth.

``build_paper.py`` renders this into both the IEEEtran LaTeX source and a
two-column Word document, so the two cannot drift apart.

Inline markup is deliberately tiny: **bold**, *italic*, `code`. Everything
else is plain text, and the renderers handle escaping. Equations carry both a
LaTeX form and a plain-text fallback.
"""

TITLE = ("Does Anticipated Human--Robot Interaction Transfer Between "
         "Deployments? A Cross-Location Study on the PAR-D Dataset")

# One block per author, laid out side by side as in the reference paper:
# name, department, school, university, city, then contact address.
AUTHORS = [
    {"name": "K. Thilak Kumar",
     "dept": "Department of Robotics and Artificial Intelligence",
     "email": "bl.en.u4rae24026@bl.students.amrita.edu"},
    {"name": "K. Sai Kowshik",
     "dept": "Department of Robotics and Artificial Intelligence",
     "email": "bl.en.u4rae24035@bl.students.amrita.edu"},
    {"name": "Prakash Marimuthu K",
     "dept": "Department of Mechanical Engineering",
     "email": "k_prakash@blr.amrita.edu"},
]

# Lines shared by every author block, printed under the department.
AFFILIATION_LINES = [
    "Amrita School of Engineering",
    "Amrita Vishwa Vidyapeetham",
    "Bengaluru, India",
]

ABSTRACT = (
    "A social robot that could tell which passer-by is about to approach it "
    "would have time to prepare rather than react. Whether a model learns "
    "that skill or merely learns the room it was trained in is a separate "
    "question, and one that single-site evaluations cannot answer. We study "
    "it directly using the two lobby deployments in the PAR-D dataset. "
    "Training, tuning and threshold selection are confined to the first "
    "lobby; the second is scored once, after every decision is frozen. "
    "Each 0.5 s observation window is described by 351 skeleton-orientation "
    "and robot-relative features, summarised by their mean, standard "
    "deviation and change across the window, giving a 1053-dimensional input "
    "to a gradient-boosted tree ensemble. On 55,042 held-out windows the "
    "frozen model reaches a positive-class F1 of 0.3371 with a ROC-AUC of "
    "0.8801. The gap between those two figures is the main result: the "
    "ranking the model produces survives the change of building, while the "
    "decision threshold calibrated in the first lobby does not. We further "
    "report an audit of our own feature-pruning decision, which was "
    "originally made with the test lobby visible. Re-running that decision "
    "under a leakage-controlled protocol over 250 cross-validation fits "
    "leaves the chosen value defensible but not uniquely optimal, and we "
    "state plainly what the audit does and does not repair."
)

KEYWORDS = ("Human--robot interaction, intent prediction, cross-location "
            "generalization, domain shift, skeleton-based behaviour "
            "analysis, class imbalance, gradient boosting")

# ---------------------------------------------------------------------------
# Body
# ---------------------------------------------------------------------------
SECTIONS = [
("Introduction", [
 ("p", "A robot standing in a building lobby is watched by far more people "
       "than it ever interacts with. Most walk past. A few slow down, turn "
       "their torso toward it, and close the remaining distance. If the robot "
       "can separate those few from the rest before contact, it gains a "
       "second or two to orient its head, interrupt a low-priority task, or "
       "begin a greeting. Reacting after an interaction has started gives up "
       "that margin."),

 ("p", "Anticipating the approach is not a new problem. The PAR-D dataset "
       "[1] was released with an anticipatory label and machine learning "
       "baselines for this task. What the published baselines do not address, "
       "and what matters for any robot that will be moved, is whether the "
       "learned behaviour transfers. Deployment sites differ in lighting, "
       "floor plan, camera placement, approach geometry and foot traffic. A "
       "feature such as the robot's own position in the room is perfectly "
       "predictive inside one lobby and meaningless in the next. A model that "
       "has latched onto such a feature will cross-validate well and fail on "
       "redeployment, and a within-site evaluation will not reveal it."),

 ("p", "PAR-D contains two lobby deployments of the same robot, which makes a "
       "direct test possible. We train on the first, confine every modelling "
       "decision to it, freeze the configuration, and score the second once. "
       "The question is not how accurate the model is but how much accuracy "
       "is left after the move."),

 ("p", "The answer has a specific shape. Ranking quality transfers well: the "
       "model orders interacting from non-interacting people in the unseen "
       "lobby with a ROC-AUC of 0.8801. Thresholded decision quality "
       "transfers considerably worse, with a positive-class F1 of 0.3371 at "
       "the frozen cut-off. The gap between the two is more useful than "
       "either number alone, because it identifies the component that breaks."),

 ("p", "This paper contributes a cross-location protocol for anticipatory "
       "interaction prediction, with session-level splitting and one scored "
       "pass over the held-out deployment; an audit of the feature space for "
       "channels that encode location rather than behaviour; an ablation "
       "isolating what each temporal summary contributes to transfer; and an "
       "audit of a selection-bias flaw in our own procedure, including the "
       "part of it that cannot be repaired after the fact."),
]),

("Literature Survey", [
 ("h", "Anticipatory interaction in HRI datasets"),
 ("p", "Thompson et al. [1] introduced PAR-D with the `future_interaction` "
       "label used here, recording two lobby deployments of the Shutter robot "
       "with Azure Kinect skeleton tracking and synchronised robot pose. The "
       "reported evaluations use within-lobby splits, so the dataset makes a "
       "cross-deployment comparison possible without performing one."),

 ("h", "Intention to interact and engagement"),
 ("p", "Abbate et al. [2] predict a person's intention to interact with a "
       "service robot using a self-supervised formulation that avoids manual "
       "intent annotation, at a single site. Bohus and Horvitz [3] model "
       "multiparty engagement in open-world dialog, inferring when a person "
       "intends to begin or end an engagement with a situated system; the "
       "emphasis is conversational state rather than approach geometry, and "
       "the deployment is again single-site."),

 ("h", "Anticipation from body cues"),
 ("p", "Duarte et al. [4] read handover and placing intentions from gaze and "
       "arm kinematics on an iCub platform, in one round-table scenario with "
       "few participants. Yang et al. [5] fuse modalities to anticipate turn "
       "boundaries in human-robot dialogue. Neither varies the physical "
       "environment."),

 ("h", "Pedestrian intention estimation"),
 ("p", "Outside robotics the closest analogue is crossing-intent prediction: "
       "a rare, behaviourally-signalled, safety-relevant event inferred from "
       "short observation of body motion. Rasouli et al. [6] released PIE for "
       "this task from an on-board vehicle camera. The viewpoint is single "
       "and vehicle-mounted, and cross-environment transfer is not the "
       "evaluation axis."),

 ("h", "Research gap"),
 ("p", "Table I summarises the studies surveyed. Each trains and tests within "
       "one physical setting. None reports how much performance survives a "
       "move to a second deployment, and none isolates which parts of a "
       "skeleton-plus-robot-pose representation describe behaviour rather "
       "than the room. These two points motivate this work."),

 ("table", {
   "caption": "Representative related studies.",
   "label": "tab:related",
   "columns": ["Study", "Subject", "Cross-site"],
   "align": "lll",
   "rows": [
     ["Thompson et al. [1]", "PAR-D dataset and baselines", "No"],
     ["Abbate et al. [2]", "Intention to interact, self-supervised", "No"],
     ["Bohus and Horvitz [3]", "Multiparty engagement modelling", "No"],
     ["Duarte et al. [4]", "Action anticipation from gaze and arm", "No"],
     ["Yang et al. [5]", "Turn-taking prediction, multimodal", "No"],
     ["Rasouli et al. [6]", "Pedestrian crossing intent", "No"],
     ["This work", "Train in one lobby, test in another", "**Yes**"],
   ]}),
]),

("Dataset", [
 ("p", "PAR-D records people approaching and interacting with the Shutter "
       "social robot across two building lobbies. Sensing is Azure "
       "Kinect-derived skeleton tracking together with robot and cart pose, "
       "resampled to a common 5 Hz grid. After cleaning, the corpus used here "
       "holds 111,161 frame-rows covering 1,817 unique person-session units "
       "drawn from 2,429 tracked people. Table II summarises the two "
       "deployments."),

 ("table", {
   "caption": "The two deployments after cleaning and windowing.",
   "label": "tab:dataset",
   "columns": ["Property", "Lobby 1", "Lobby 2"],
   "align": "lrr",
   "rows": [
     ["Role", "train + val", "held-out test"],
     ["Recording sessions", "240", "498"],
     ["Tracked people", "578", "1,239"],
     ["Tracks usable at 0.5 s", "90.83\u2009%", "92.57\u2009%"],
     ["Evaluation windows", "13,145", "55,042"],
     ["Positive windows", "375", "2,664"],
     ["Positive rate", "2.85\u2009%", "4.84\u2009%"],
   ]}),

 ("p", "The target `future_interaction` is a binary annotation marking that "
       "the tracked person interacts with the robot within the dataset's "
       "labelling horizon. We treat it as an observable proxy for upcoming "
       "interaction. It is not a measurement of a person's mental state, and "
       "no psychological claim is made here."),

 ("p", "Formally, a window of observation produces a feature vector x in "
       "R^1053 with a label y in {0,1}. Windows from Lobby 1 form D1 and "
       "those from Lobby 2 form D2. A classifier f is fitted and all of its "
       "hyperparameters, thresholds and feature decisions are selected using "
       "D1 alone. The quantity of interest is the performance of f on D2, and "
       "its degradation relative to a held-out portion of D1."),

 ("p", "Three properties make this harder than the framing suggests. The "
       "positive class is rare, at 4.84\u2009% of Lobby 2 windows, so accuracy "
       "is uninformative: a classifier that always answers \u201cno "
       "interaction\u201d is 95.16\u2009% accurate with an F1 of exactly zero. "
       "Feature distributions shift between deployments even for "
       "behaviourally identical events. And PAR-D tracks are short, so a long "
       "observation window discards many of them outright."),
]),

("Preprocessing", [
 ("h", "Loading and alignment"),
 ("p", "Per-session exports of both deployments are read and tagged with "
       "their source lobby, and the skeleton, robot and cart streams are "
       "aligned to a common 5 Hz grid."),

 ("h", "Column screening"),
 ("p", "Columns that are constant, mostly missing, or raw string fields are "
       "dropped rather than imputed, on the grounds that filling a mostly "
       "absent channel manufactures signal."),

 ("h", "Imputation"),
 ("p", "Remaining gaps are filled within each tracked unit by forward-fill "
       "then backward-fill, with a per-column median as a final fallback. "
       "Imputing within a track rather than across the table matters here: "
       "filling across track boundaries would mix one person's pose into "
       "another's."),

 ("h", "Removing location cues"),
 ("p", "Candidate columns are partitioned by keyword into a "
       "relative-position family, holding distances and angles between the "
       "person and the robot or its cart, and a skeleton family holding the "
       "person's own body configuration. A fused set is their union."),

 ("p", "Our first implementation produced results that were too good to "
       "believe. The cause was the keyword rule: the token matching "
       "robot-relative quantities also matched the robot's own absolute pose "
       "in the lobby coordinate frame. The robot does not move, so those "
       "columns are constant per deployment and act as a location "
       "fingerprint. A distribution check confirmed it, with standardized "
       "mean differences between lobbies above 10 for these columns against "
       "below 1 for genuine behavioural features. We therefore drop all "
       "absolute robot and cart pose columns, including their cyclical "
       "encodings, and raw absolute skeleton joint coordinates, which are "
       "expressed in each lobby's own camera frame. Joint quaternions and "
       "sine/cosine angle encodings are kept: orientation does not depend on "
       "where the camera origin sits, so it can transfer."),

 ("h", "Orientation pruning"),
 ("p", "Within the surviving 384-column fused set, each feature is scored on "
       "its correlation with the target inside Lobby 1 and on a "
       "between-lobby distribution-shift statistic we call `lobby_shift`, "
       "the standardized mean difference of the feature's distribution "
       "between the two deployments. Thirty-three orientation and "
       "quaternion-derived features were simultaneously weak individual "
       "predictors and comparatively location-dependent, with `lobby_shift` "
       "above 0.6, and were pruned. This leaves 351 base features. Section "
       "VIII returns to how that cut-off was chosen, which is not a clean "
       "part of this work."),

 ("h", "Splitting"),
 ("p", "Splitting is at the level of the recording session, never by row. "
       "Consecutive frames of one tracked person are strongly correlated, and "
       "a row-level split would place near-duplicate windows on both sides "
       "and inflate every metric. Lobby 1 contributes 192 training and 48 "
       "validation sessions; all 498 Lobby 2 sessions are held out. An "
       "assertion checks that no session identifier appears on both sides."),
]),

("Method", [
 ("figure", {
   "file": "fig_pipeline",
   "wide": False,
   "caption": "Proposed pipeline. Every decision is made on Lobby 1 and fixed "
              "before the held-out deployment is scored.",
   "label": "fig:pipeline"}),

 ("h", "Temporal aggregation"),
 ("p", "A single frame conveys posture but not approach. Each observation "
       "window of T frames is reduced, per base feature j, to three numbers: "
       "the mean, the standard deviation, and the change across the window."),

 ("eq", {
   "tex": r"\mu_j=\frac{1}{T}\sum_{t=1}^{T}x_t^{(j)},\quad "
          r"\sigma_j=\sqrt{\frac{1}{T}\sum_{t=1}^{T}\!\left(x_t^{(j)}-\mu_j\right)^{2}},\quad "
          r"\Delta_j=x_T^{(j)}-x_1^{(j)}",
   "text": "mu_j = (1/T) sum_t x_t^(j),   sigma_j = sqrt((1/T) sum_t "
           "(x_t^(j) - mu_j)^2),   Delta_j = x_T^(j) - x_1^(j)"}),

 ("p", "Concatenating these over all 351 base features gives the "
       "1053-dimensional model input, ordered as all means, then all standard "
       "deviations, then all deltas. The mean states where the person is and "
       "how they are oriented; the standard deviation separates a steady walk "
       "from turning or hesitation; the delta carries direction of change, "
       "the only one of the three that distinguishes closing on the robot "
       "from walking away."),

 ("h", "Classifier"),
 ("p", "We compare logistic regression, random forests and gradient-boosted "
       "trees under identical features and splits. The frozen configuration "
       "uses XGBoost [7] with 100 estimators, maximum depth 6, learning rate "
       "0.1, log-loss as the evaluation metric and seed 42. The positive "
       "class is reweighted by `scale_pos_weight` set to the "
       "negative-to-positive ratio of each training fold, 34.2475 for the "
       "full training split."),

 ("h", "Decision threshold"),
 ("p", "The threshold is itself a parameter and was selected inside Lobby 1. "
       "A five-fold session-level cross-validation sweep maximises mean "
       "positive-class F1 at 0.4, with a cross-validated F1 of 0.3971 against "
       "0.3915 at the conventional 0.5. The curve is flat near its maximum, "
       "so the choice is not knife-edge. The classification threshold of 0.4 "
       "and the feature-pruning threshold of 0.6 are unrelated parameters "
       "that happen to be nearby numbers; conflating them is an easy mistake "
       "when reading the configuration."),
]),

("Experimental Setup", [
 ("p", "Metrics are positive-class precision, recall and F1 together with the "
       "areas under the precision-recall and ROC curves. Accuracy is excluded "
       "for the reason given in Section III. Following common practice for "
       "imbalanced problems [8], [9], we treat PR-AUC as the primary ranking "
       "metric and report ROC-AUC alongside rather than in place of it."),

 ("p", "One reporting convention is worth stating because it is a frequent "
       "source of mismatched numbers. We compute PR-AUC as the trapezoidal "
       "area under the precision-recall curve. Average precision, a different "
       "estimator of the same quantity, returns 0.2892 on the identical "
       "probability vector where the trapezoidal form returns 0.2890. Both "
       "are defensible; we use the trapezoidal form throughout and flag the "
       "difference so that reproductions match."),

 ("p", "Two baselines frame the results. A majority-class predictor achieves "
       "95.16\u2009% accuracy on Lobby 2 and an F1 of 0.0000. An "
       "always-positive predictor achieves an F1 of 0.0923, the meaningful "
       "floor under this class balance. Implementation uses scikit-learn [10] "
       "and XGBoost. A single configuration trains in roughly 70 s on the "
       "development machine, an Intel Core i5-13450HX."),
]),

("Results", [
 ("h", "Feature group, classifier and window"),
 ("p", "An initial grid covered three feature groups, five window lengths and "
       "three classifiers. Table III reports the 0.5 s row. Gradient boosting "
       "dominates the linear and bagged alternatives on both within-location "
       "F1 and cross-location PR-AUC, which is unsurprising given a "
       "high-dimensional input with strong interactions between distance, "
       "orientation and motion."),

 ("table", {
   "caption": "Feature group and classifier at a 0.5 s window. Cross-location "
              "figures use the grid's default 0.5 cut-off, not the frozen 0.4.",
   "label": "tab:grid",
   "columns": ["Features", "Classifier", "Within F1", "Cross F1", "Cross PR-AUC"],
   "align": "llrrr",
   "rows": [
     ["fused", "LogReg", "0.2516", "0.2405", "0.1385"],
     ["fused", "RandomForest", "0.3114", "0.3259", "0.2587"],
     ["fused", "XGBoost", "**0.3836**", "0.3275", "**0.2890**"],
     ["relative", "XGBoost", "0.2253", "**0.3347**", "0.2411"],
     ["skeleton", "XGBoost", "0.3084", "0.3236", "0.2450"],
   ]}),

 ("p", "Table III also carries a trap we were careful not to fall into. The "
       "relative-position group posts the highest cross-location F1, 0.3347 "
       "against 0.3275. Selecting on that column would be selecting on the "
       "test deployment. The final choice came from the separate "
       "Lobby-1-only cross-validation, which selects the fused set with a "
       "cross-validated F1 of 0.3915; the fused set also holds the best "
       "cross-location PR-AUC by a clear margin."),

 ("p", "Window length behaves monotonically and then collapses. Table IV "
       "reports performance together with track retention, because the two "
       "are confounded: a longer window dilutes a brief cue and also discards "
       "any track shorter than itself, so the evaluation set at 4 s is both "
       "smaller and biased toward unusually long tracks."),

 ("table", {
   "caption": "Observation window: performance and the data it costs "
              "(fused features, XGBoost).",
   "label": "tab:window",
   "columns": ["Window", "Within F1", "Cross F1", "Cross PR-AUC", "L2 tracks kept"],
   "align": "lrrrr",
   "rows": [
     ["0.5 s", "**0.3836**", "**0.3275**", "**0.2890**", "92.57\u2009%"],
     ["1.0 s", "0.3764", "0.2829", "0.2731", "88.54\u2009%"],
     ["2.0 s", "0.3213", "0.2371", "0.2234", "74.98\u2009%"],
     ["3.0 s", "0.1933", "0.1036", "0.0961", "58.03\u2009%"],
     ["4.0 s", "0.2537", "0.0035", "0.0392", "39.71\u2009%"],
   ]}),

 ("h", "Cross-location result"),
 ("p", "The frozen configuration was applied to Lobby 2 once. Table V gives "
       "the result, Table VI the confusion matrix over all 55,042 windows, "
       "and Fig. 2 the corresponding curves."),

 ("table", {
   "caption": "Frozen evaluation on the held-out Lobby 2 deployment "
              "(threshold 0.4, 55,042 windows, 2,664 positive).",
   "label": "tab:frozen",
   "columns": ["Metric", "Value", "Baseline"],
   "align": "lrr",
   "rows": [
     ["Positive-class F1", "**0.3371**", "0.0923"],
     ["Precision", "0.3135", "0.0484"],
     ["Recall", "0.3645", "1.0000"],
     ["PR-AUC", "0.2890", "0.0484"],
     ["ROC-AUC", "**0.8801**", "0.5000"],
   ],
   "note": "Baseline is the always-positive predictor, except ROC-AUC where "
           "it is chance."}),

 ("table", {
   "caption": "Confusion matrix, held-out Lobby 2.",
   "label": "tab:cm",
   "columns": ["", "Predicted: no", "Predicted: yes"],
   "align": "lrr",
   "rows": [
     ["Actual: no interaction", "50,252", "2,126"],
     ["Actual: interaction", "1,693", "971"],
   ]}),

 ("figure", {
   "file": "fig_curves",
   "wide": True,
   "caption": "Held-out Lobby 2. (a) Precision-recall against a chance level "
              "of 0.0484. (b) ROC. The contrast between the two is this "
              "paper's main observation: ranking quality transfers, the "
              "operating point does not.",
   "label": "fig:curves"}),

 ("p", "Read together these say something more specific than any single "
       "figure. A ROC-AUC of 0.8801 in a building the model has never seen "
       "means it ranks an interacting person above a non-interacting one "
       "about 88\u2009% of the time; the behavioural signal is shared between "
       "deployments and is learnable. A PR-AUC of 0.2890 against a base rate "
       "of 0.0484 is a six-fold improvement, confirming the ranking survives "
       "the imbalance rather than being an artefact of it. The F1 of 0.3371 "
       "says that turning that ranking into a hard decision at a cut-off "
       "fixed elsewhere recovers about 36\u2009% of true interactions while "
       "roughly 69\u2009% of the alarms raised are false."),

 ("p", "Against the within-location reference the degradation is 14.6\u2009% "
       "relative in F1, from 0.3836 to 0.3275 at a common threshold, and "
       "27.8\u2009% in PR-AUC, from 0.4003 to 0.2890. That PR-AUC falls "
       "roughly twice as far indicates that the ordering of borderline cases, "
       "and not only the position of one cut-off, is affected by the change "
       "of environment."),

 ("h", "Temporal representation"),
 ("p", "Table VII isolates the three summary statistics under an identical "
       "feature set, window, classifier and split, with the threshold held at "
       "0.5 so the comparison is not entangled with the later threshold "
       "selection."),

 ("table", {
   "caption": "Temporal representation ablation.",
   "label": "tab:temporal",
   "columns": ["Representation", "Dim.", "Within F1", "Cross F1", "Cross PR-AUC"],
   "align": "lrrrr",
   "rows": [
     ["Mean only", "351", "0.3459", "0.2878", "0.2315"],
     ["Mean + std", "702", "0.3427", "0.2922", "0.2603"],
     ["Mean + std + delta", "1053", "**0.3836**", "**0.3275**", "**0.2890**"],
   ]}),

 ("p", "The progression is more interesting than the final row. Adding the "
       "standard deviation lifts cross-location PR-AUC from 0.2315 to 0.2603 "
       "while leaving within-location F1 essentially flat, which makes "
       "within-window variability a transferable cue more than a locally "
       "discriminative one. Adding the delta then improves everything at "
       "once. This matches the physical reading: direction of motion relative "
       "to the robot is behavioural, and unlike position it does not depend "
       "on the room."),

 ("h", "Robustness and runtime"),
 ("p", "Repeating the Lobby-1 selection procedure under five seeds gives a "
       "cross-validated F1 of 0.3983 with a standard deviation of 0.0122, so "
       "the selection is stable rather than seed-dependent. This check ran on "
       "Lobby 1 cross-validation; Lobby 2 was scored once, with the single "
       "seed-42 frozen model, and was not evaluated five times."),

 ("p", "Inference cost is negligible against the 5 Hz sensing cadence. Over "
       "500 repetitions, feature preparation takes 0.0517 ms and the forward "
       "pass 0.2199 ms, a total of 0.2716 ms with a standard deviation of "
       "0.0978 ms. This measures model computation only, excluding capture, "
       "skeleton extraction, synchronisation and actuation, and is not "
       "end-to-end system latency."),
]),

("Discussion and Limitations", [
 ("p", "The practical finding is the dissociation between ranking and "
       "decision. A threshold is a statement about absolute probability, and "
       "absolute probability depends on base rates and feature distributions "
       "that shift between sites. The positive rate is 2.85\u2009% in Lobby 1 "
       "and 4.84\u2009% in Lobby 2; a cut-off tuned where positives are rarer "
       "sits in the wrong place where they are more common, even when the "
       "relative ordering of individuals is largely preserved. Failure cases "
       "support this. Among the errors we inspected, a false positive scored "
       "0.40011 and a false negative 0.39999953, both within 10^-4 of the "
       "cut-off. Those are threshold failures, not failures of the learned "
       "representation."),

 ("p", "Three deployment implications follow. Used as a ranking signal the "
       "model needs no absolute calibration and exploits the part that "
       "transfers best. Used as a detector it should have its threshold "
       "recalibrated per site, which is far cheaper than retraining and is "
       "the experiment we would run next. Error costs are also asymmetric: "
       "preparing for an approach that does not happen is cheap, missing one "
       "is not, so an operating point favouring recall is defensible."),

 ("h", "Auditing our own pruning decision"),
 ("p", "The `lobby_shift` cut-off of 0.6 was selected during an early "
       "exploratory stage in which Lobby 2 cross-location F1 had already been "
       "inspected. A held-out test deployment therefore influenced a "
       "feature-selection decision. We report this rather than quietly "
       "re-running the pipeline."),

 ("p", "To measure how much that decision depended on having seen Lobby 2, we "
       "re-ran it under a protocol that reads no Lobby 2 label, prediction or "
       "metric. A selection rule was fixed before any result was inspected: "
       "the cut-off maximising mean positive-class F1 across five-fold "
       "session-level cross-validation within Lobby 1, at decision "
       "probability 0.5. Ten candidate cut-offs plus no pruning were "
       "evaluated over five seeds, giving 250 fits, all of which completed. "
       "Before any model was fitted we verified that the rebuilt feature "
       "windows were identical to the cached windows used by the frozen "
       "pipeline, with a maximum absolute difference of zero across all 1053 "
       "columns."),

 ("figure", {
   "file": "fig_audit",
   "wide": False,
   "caption": "Mean paired difference in cross-validated F1 between each "
              "alternative cut-off and the frozen 0.6, on 25 matched "
              "seed-by-fold cells, with 95\u2009% confidence intervals. "
              "Intervals crossing zero mark cut-offs the Lobby 1 data cannot "
              "separate from 0.6.",
   "label": "fig:audit"}),

 ("p", "Fig. 3 gives the outcome. Under paired t-tests and Wilcoxon "
       "signed-rank tests on 25 matched cells, no cut-off from 0.4 upward "
       "differs significantly from 0.6 after Holm correction; every interval "
       "crosses zero and the largest effect size among them is a Cohen's dz "
       "of \u22120.33. Only aggressive pruning differs, and it is worse, at "
       "dz = \u22121.09 for 0.3 and \u22122.04 for 0.2. The frozen value "
       "ranks second of ten on the pre-registered selector and first of ten "
       "at the operating point actually used. The fold-to-fold standard "
       "deviation is 0.0874, roughly 24 times the 0.0036 spread across the "
       "top four cut-offs, and three different cut-offs win across the five "
       "seeds. So 0.6 is consistently competitive, every cut-off from 0.4 "
       "upward is indistinguishable, and 0.6 was not the argmax of the "
       "pre-registered rule."),

 ("p", "One limitation of that audit cannot be engineered away. `lobby_shift` "
       "is by definition a comparison between the two lobbies, so the pruning "
       "criterion uses unlabelled Lobby 2 covariates by construction. What "
       "the re-run controls is the cut-off applied to that statistic. That is "
       "a strictly weaker use of the test deployment, not an absence of it, "
       "and the frozen model was trained under the original procedure."),

 ("h", "Other limitations"),
 ("p", "Transfer is demonstrated across one pair of lobbies, which "
       "establishes that transfer is possible, not that it is general. Both "
       "deployments use the same robot, so robot identity and location "
       "effects cannot be separated. The evaluation is location-held-out but "
       "not subject-disjoint, because PAR-D provides no reliable persistent "
       "person identifier, so the same individual could appear in both "
       "lobbies. The target is a proxy label rather than a measurement of "
       "intent, and the 4.84\u2009% positive rate bounds the precision "
       "attainable at any useful recall."),

 ("p", "On reproducibility, our verification reproduced predictions from "
       "cached 1053-dimensional inputs rather than rebuilding features from "
       "raw sensor data end to end. Within that scope every reported metric "
       "and every confusion-matrix cell matched exactly, with per-row "
       "probabilities agreeing to within 3 x 10^-8. That is "
       "floating-point-level agreement and we do not describe it as "
       "bit-identical reproduction."),
]),

("Conclusion", [
 ("p", "We asked whether a model trained to anticipate human-robot "
       "interaction in one building lobby still does so in another, and "
       "answered it with a single scored pass over a held-out deployment "
       "after freezing every decision. The frozen model reaches a "
       "positive-class F1 of 0.3371, a PR-AUC of 0.2890 and a ROC-AUC of "
       "0.8801 on 55,042 unseen windows."),

 ("p", "The useful result is the gap between the last two. Anticipatory "
       "signal transfers across deployments; a decision threshold calibrated "
       "in one of them does not. Representation choices mattered more than "
       "model choice: removing absolute pose, adding the change-across-window "
       "term and keeping the observation window short each contributed more "
       "to transferable performance than any hyperparameter we tuned. Longer "
       "windows hurt twice, diluting a brief cue and discarding most tracks."),

 ("p", "We also reported an audit of our own selection procedure, which "
       "leaves the pruning cut-off defensible on Lobby-1 evidence without "
       "establishing it as optimal and does not undo the original exposure of "
       "the test deployment. Future work should test a third site, separate "
       "robot identity from location with a second platform, evaluate "
       "per-site threshold recalibration, and construct a pruning criterion "
       "that uses no information from the target deployment at all."),
]),
]

REFERENCES = [
 "S. Thompson, A. Li, J. Lee, Y. Sun, J. Han, A. Pandey, and M. Vázquez, "
 "“PAR-D: People approaching robots database,” in Proc. 26th ACM "
 "Int. Conf. Multimodal Interaction (ICMI), 2024.",

 "G. Abbate, A. Giusti, A. Paolillo, B. Gromov, L. Gambardella, and "
 "A. Rizzoli, “Self-supervised prediction of the intention to interact "
 "with a service robot,” Robotics and Autonomous Systems, 2024. "
 "[Online]. Available: arXiv:2309.07477",

 "D. Bohus and E. Horvitz, “Models for multiparty engagement in "
 "open-world dialog,” in Proc. SIGDIAL Conf., 2009, pp. 225–234.",

 "N. F. Duarte, M. Raković, J. Tasevski, M. I. Coco, A. Billard, and "
 "J. Santos-Victor, “Action anticipation: Reading the intentions of "
 "humans and robots,” IEEE Robotics and Automation Letters, vol. 3, "
 "no. 4, pp. 4132–4139, 2018.",

 "J. Yang et al., “Gated multimodal fusion with contrastive learning "
 "for turn-taking prediction in human-robot dialogue,” in Proc. IEEE "
 "Int. Conf. Acoustics, Speech and Signal Processing (ICASSP), 2022.",

 "A. Rasouli, I. Kotseruba, T. Kunic, and J. K. Tsotsos, “PIE: A "
 "large-scale dataset and models for pedestrian intention estimation and "
 "trajectory prediction,” in Proc. IEEE/CVF Int. Conf. Computer Vision "
 "(ICCV), 2019, pp. 6262–6271.",

 "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting "
 "system,” in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and "
 "Data Mining, 2016, pp. 785–794.",

 
 "J. Davis and M. Goadrich, “The relationship between precision-recall "
 "and ROC curves,” in Proc. 23rd Int. Conf. Machine Learning (ICML), "
 "2006, pp. 233–240.",

 "T. Saito and M. Rehmsmeier, “The precision-recall plot is more "
 "informative than the ROC plot when evaluating binary classifiers on "
 "imbalanced datasets,” PLOS ONE, vol. 10, no. 3, e0118432, 2015.",

 "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” "
 "Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
]
