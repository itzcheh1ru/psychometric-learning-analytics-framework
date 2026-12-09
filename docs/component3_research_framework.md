# Component 3 Research Framework

## Status and scope

This is the research framework and interpretation boundary for the verified
six-week Component 3 diary dataset. The explainable descriptive pattern
analysis and recommendation engine are separate from the exploratory ML
experiment. A submitted-record student analysis service now combines them;
the existing page renders its summary in current components without an
HTML/CSS redesign.

The verified canonical data contains 605 student-week observations from 101
participants. One participant is missing Week 2; 100 participants have all six
weeks. Missing observations remain missing. Pattern categories below are
provisional concepts, not findings about this cohort.

## A. Research framework

### Research objective

> To analyse how undergraduate students' AI-assisted and independent study
> behaviours evolve over six weeks, identify interpretable study-behaviour
> patterns, explain the evidence behind those patterns, and provide
> personalised learning recommendations.

### Analytical model

The unit of observation is a participant-week. For each participant, the
framework will describe the five dimensions in section B, preserve each
observed weekly value, and derive longitudinal indicators only when the
underlying variable has enough valid observations.

The analysis proceeds in this order:

1. Establish participant-week coverage and measurement availability.
2. Describe weekly observations without replacing missing values.
3. Derive within-participant changes and summaries with their week span and
   valid observation count.
4. Describe an observed study pattern using multiple indicators, not a single
   threshold or score.
5. Show which weeks and variables support each interpretation.
6. Offer a proportionate, optional recommendation only when its evidence is
   sufficient.

A “balanced pattern” or “changing pattern” describes observed study behaviour;
it does not mean ideal, better, or more effective. “Increasing AI-assisted
behaviour” and “decreasing independent study” describe reported behaviour,
not a judgement about the student.

### Evidence boundaries

- The questionnaire measures self-reported weekly study behaviour. It does
  not measure learning achievement, the accuracy of AI responses, or
  cognitive offloading directly.
- Self-Regulated Learning (SRL) concepts may be used only as cautious
  interpretations of supported variables such as reported study methods,
  follow-up prompting, and prompt-detail ratings. These are not a complete
  measure of the SRL framework.
- Workload and productivity are reported perceptions. Their co-occurrence
  with study changes is descriptive and does not establish cause.
- Every profile must expose its observed weeks, missingness, indicators, and
  limitations. If evidence is insufficient or mixed, report that rather than
  forcing a pattern label.

## B. Feature dictionary and analytical dimensions

| Dimension | Raw variables | Derived features | Interpretation and limitations |
|---|---|---|---|
| **1. AI-assisted versus independent learning balance** | `ai_study_hours`, `independent_study_hours`, `study_week` | Existing weekly features: `total_recorded_study_hours`, `ai_study_share`, `independent_study_share`, `ai_hours_change`, `ai_share_change`, `independent_share_change`. Proposed profile features: first/latest observed values, endpoint change, slope when eligible, variability, extrema, and direction changes. | Shares describe the division of the two reported hour types, not all learning activity or learning quality. Calculate a share only when both hour values are observed and their sum is positive. Since the two shares sum to 100%, their changes are opposites and should not be treated as independent evidence. |
| **2. Study consistency and change** | `study_week`, both study-hour fields, `learning_activity`, `study_methods`, `prompt_change`, `prompt_change_reason` | Existing `study_pattern_shift` and weekly changes; proposed absolute and signed changes, elapsed-week-aware change rates, direction reversals, run lengths, categorical transitions, and variability summaries. | Describes stability or change in the observed series. `study_pattern_shift` is the average absolute change in two complementary shares, so it is mathematically equivalent to the absolute AI-share change when both shares exist. Do not count it as a separate corroborating signal. A skipped week is a gap, not an observed transition. |
| **3. GenAI prompt behaviour** | `ai_sessions`, `prompt_count`, `prompt_purpose`, `other_prompt_purposes`, `prompt_detail`, `follow_up_prompt_behaviour`, `follow_up_prompt_measure`, `prompt_change`, `prompt_change_reason`, `prompt_detail_change` | Existing `prompt_frequency` (the same value as `prompt_count`) and `prompt_count_change`; proposed prompts per AI-supported session when both counts are observed and sessions are greater than zero, purpose-category breadth, and week-to-week category/rating transitions. | Describes reported volume, purpose, and self-reported prompting behaviour. Prompt counts do not establish prompt quality or whether AI output was checked. Week 1 follow-up prompting is a frequency question; Weeks 2–6 use an agreement statement. Do not interpret those measures as a directly comparable six-week scale. Prompt-detail ratings are self-report, not text-derived complexity. |
| **4. Workload and perceived productivity** | `workload_pressure`, `perceived_productivity`, `ai_study_hours`, `independent_study_hours`, `prompt_count`, `study_week` | Existing ordinal encodings `workload_pressure_numeric` and `perceived_productivity_numeric`; proposed first/latest categories, category transitions, and week-aligned co-occurrence summaries with study or prompt changes. | Productivity is perceived, not an objective outcome. Workload categories are ordinal, and the numeric encodings must not be treated as precise interval measurements. Co-occurrence does not establish that workload caused a behaviour change. |
| **5. Learning activities and study methods** | `learning_activity`, `study_methods`, `study_week` | Existing fixed-vocabulary indicators; proposed per-participant category frequencies, method breadth, weeks observed per method, activity/method transitions, and first/latest categories. | `learning_activity` is the participant's main reported activity; `study_methods` is multi-select and its categories can co-occur. These responses describe reported strategy use, not strategy quality or efficacy. Active recall, practice problems, note-making, and other listed methods can support limited SRL-related discussion, but do not measure the complete SRL framework. |

### SRL interpretation boundary

Study-method choices, prompt-detail ratings, and follow-up prompting may be
discussed as specific reported behaviours that can relate to learning
strategies or monitoring. The questionnaire does not comprehensively measure
goal setting, planning, self-efficacy, monitoring, reflection, motivation, or
the full SRL cycle. Do not calculate an SRL score or claim that the survey
measures complete SRL.

## C. Longitudinal indicator dictionary

All indicators are participant-specific and variable-specific. Every reported
summary must include the number of valid observations and the weeks used.

| Indicator | Definition | Evidence requirement and reporting rule |
|---|---|---|
| **Week 1 value** | The observed value in study Week 1. | Report missing if not recorded; do not substitute the first available later week. |
| **First observed value** | The earliest valid observed value for the variable. | Report its actual study week; it may differ from Week 1. |
| **Week 6 value** | The observed value in study Week 6. | Report missing if not recorded; do not substitute an earlier value. |
| **Latest observed value** | The most recent valid observation for the variable. | Report its actual study week; it may differ from Week 6. |
| **Overall change** | Latest observed value minus first observed value. For shares, report percentage-point change; for hours and counts, preserve their units. | Requires at least two valid observations. State both endpoint weeks and the elapsed number of study weeks. |
| **Weekly change** | Difference between observations in adjacent calendar weeks. | Calculate only when both weeks are observed. If comparing across a gap, label the endpoints and gap; do not call it a one-week change. A rate per elapsed week may be shown separately and must be labelled. |
| **Trend / slope** | Descriptive linear slope against actual study-week number for a numeric variable. | Calculate only with at least four valid observations from four distinct study weeks. State n, week span, units per week, and that six occasions provide a short series. If the series is visibly non-linear, the slope is only a coarse summary and must be accompanied by the weekly values. Do not infer a trend when this minimum is unmet. |
| **Variability** | Within-person spread, such as standard deviation and range for suitable numeric measures; category distribution for ordinal measures. | Numeric variability requires at least three valid weeks. For workload and productivity, prefer category counts, transitions, and median/mode; do not assume equal spacing between response categories. |
| **Consistency** | A descriptive account of spread, direction reversals, repeated states, and gaps across observed weeks. | Report continuous evidence (for example, spread and reversal count); do not introduce a high/low consistency threshold until it is pre-specified and justified. Missingness is not inconsistency. |
| **Maximum / minimum** | Highest and lowest observed values for a numeric variable, with the corresponding weeks. | Requires at least two valid observations. These extrema are descriptive and may be sensitive to self-report error. |
| **Pattern transitions** | Changes between consecutive observed states, including activity, method, workload, productivity, and prompt categories; numeric share transitions retain their signed magnitude. | State the source and destination weeks. Do not imply a transition through an unobserved week. For multi-select methods and purposes, distinguish additions/removals from a single-category switch. |

For AI and independent study shares, both hour variables must be present and
their combined hours must be greater than zero. A missing or zero denominator
means the share is undefined, not zero. Do not impute it. Ordinal category
codes may be used for ordering but not treated as precise continuous scores.

## Participant six-week behavioural profile

Each participant profile should contain:

1. **Coverage:** observed weeks, missing weeks, and valid n for every
   dimension; distinguish an unasked Week 1 item from a missing response when
   the source schema supports that distinction.
2. **Weekly evidence:** the observed six-week series, preserving missing
   weeks and category selections.
3. **Longitudinal summaries:** eligible first/latest values, endpoint changes,
   weekly changes, slope, variability, extrema, and transitions from section
   C. Omit an indicator when its evidence requirement is not met.
4. **Observed study pattern:** a provisional category only if the
   pre-specified, multidimensional evidence criteria are met; otherwise use
   “mixed profile” or “insufficient evidence.”
5. **Interpretation evidence:** named variables, values, units, weeks, valid
   n, and any competing evidence. Do not rely on an opaque composite score.
6. **Recommendation:** optional, linked to the supporting evidence and
   written as a suggestion rather than a judgement.

The profile is a descriptive summary, not a diagnosis or student ranking.

## D. Provisional pattern dictionary

These are candidate descriptions for later evaluation. They are not assumed
to occur in the cohort, and no participant is assigned a label in this
framework document.

| Provisional category | Multidimensional evidence to examine | Boundary |
|---|---|---|
| **Balanced and Consistent** | A relatively steady observed allocation between AI-assisted and independent study across multiple valid weeks, interpreted alongside hours, shares, and variability. | “Balanced” is descriptive, not an ideal target. No fixed 50% rule or validated balance band is assumed. |
| **AI-Heavy and Changing** | A participant's AI-assisted hours/share are comparatively prominent or increasing over their observed trajectory, with corresponding evidence such as decreasing independent study or changing prompt behaviour. | “AI-heavy” must be grounded in the person's trajectory and a justified cohort reference, not a universal cutoff. It does not imply dependence or harm. |
| **Inconsistent Study Behaviour** | Repeated variability, direction reversals, or changing study allocations across several observed weeks, supported by more than one relevant indicator where available. | A single unusual week, missing week, or measurement difference is insufficient by itself. |
| **Workload-Associated Change** | A change in reported workload occurs in the same period as a change in study hours/shares, prompt behaviour, or study methods. | This is temporal co-occurrence only; it does not establish that workload caused the behaviour. |
| **Independent-Learning Focused** | Independent hours/share are comparatively prominent or sustained across the participant's observed weeks, interpreted alongside AI use, activities, and methods. | This does not imply that independent study is always preferable or that AI use is absent. |

Final labels must be based on actual observed profiles after the feature
distributions and missingness are reviewed. Before categorical assignment,
define and document any cohort-relative comparison or clustering procedure,
test sensitivity to reasonable alternatives, and permit mixed or unclassified
profiles. Do not select thresholds to make these labels appear in the data.
A “potentially concerning pattern” may be used only as a transparent signal
for review or supportive discussion; it is not a diagnosis, a judgement of
the student, or a label derived from AI share alone.

## E. Recommendation mapping

Recommendations should be optional, specific, non-judgmental, and accompanied
by the evidence that prompted them. A provisional category alone is not
sufficient evidence.

| Candidate pattern / evidence | Example recommendation | Evidence to show |
|---|---|---|
| **Balanced and Consistent:** repeated observed study-share allocation with low-to-moderate spread under pre-specified descriptive criteria. | Reflect on which tasks benefit from independent practice and which benefit from targeted AI assistance; continue the approaches the student finds useful. | Weeks observed, AI/independent hours and shares, variability, relevant activities and methods. |
| **AI-Heavy and Changing:** increasing AI-assisted behaviour and decreasing independent study supported by a multi-week trajectory. | For one selected task, try an independent first attempt, then use GenAI for a specific explanation or feedback, and compare the result with course materials. | Endpoint changes, weekly series or eligible slope, independent-study changes, prompt purpose/detail where available. |
| **Inconsistent Study Behaviour:** repeated changes or reversals across several observed weeks. | Try a small weekly study plan or reflection checkpoint and notice which task or context coincides with the changes. | Change/reversal count, valid weeks, study hours/shares, workload, activity/method transitions. |
| **Workload-Associated Change:** workload and study/prompt behaviour change in the same observed period. | Consider breaking a high-pressure task into manageable stages and choosing where independent practice or targeted AI support fits. | Paired weeks and reported workload category alongside the relevant study/prompt changes; explicitly state that this is not causal evidence. |
| **Independent-Learning Focused:** sustained or increasing independent study, with reported methods available. | Reflect on which methods (for example, active recall or practice problems) are useful, and use AI selectively if it supports a specific learning need. | Independent-study trajectory plus reported methods and AI-assisted behaviour. |

If evidence is sparse, contradictory, or affected by a measurement change,
show no pattern-specific recommendation. The system should state the evidence
gap and invite another check-in rather than assert a potentially concerning
pattern.

## F. Machine-learning research question

**Exploratory question:** Among participants with eligible adjacent-week
observations, do prior weekly study-share, prompt, workload, activity, and
study-method features improve prediction of the next calendar week's
AI-assisted study share compared with simple last-observation and
cohort-level baselines?

This is a question for a later, separately approved analysis, not a decision
to train a model now. Use only predictors observed by week *t* to predict
week *t+1*. Do not bridge a missing week and call it a one-week prediction.
Treat prompt count or other targets as separate research questions if later
justified. The short series and approximately 100 complete participants
favour simple, interpretable comparisons; they do not justify complex models
by default.

## G. Validation methodology

1. **Data and measurement audit:** confirm source provenance, participant-week
   uniqueness, consent eligibility, week assignment, schema differences,
   missingness, ranges, and privacy before analysis. Keep the conflicting
   duplicate decision and the Week 1 / repeat-week follow-up-prompt wording
   difference visible.
2. **Descriptive verification:** independently reproduce derived shares,
   changes, coverage counts, and profile summaries from the canonical rows.
   Check zero denominators, missing weeks, ordering, and units.
3. **Indicator review:** obtain research-team review of construct
   interpretation, especially prompt measures and ordinal encodings. Do not
   describe ordinal scores as interval-scaled without justification.
4. **Pattern robustness:** pre-specify any classification procedure; compare
   reasonable cohort-relative cut points or clustering choices; use
   participant-level resampling and leave-one-week-out sensitivity checks
   where appropriate. Report category stability and unclassified cases.
5. **Recommendation review:** ensure every recommendation traces to
   displayed indicators and weeks. Review wording with research and student
   representatives for clarity, non-stigmatizing tone, and overclaim risk.
   Recommendation usefulness requires a separate evaluation; it cannot be
   inferred from the diary data alone.
6. **Later predictive evaluation:** use forward-in-time validation and keep
   all records from one participant together when testing generalisation to
   new participants. Compare with last-observation and cohort baselines;
   report participant-level uncertainty, data coverage, and performance
   separately for each eligible transition. Avoid random row splits, which
   can leak participant-specific information across folds.
7. **No causal interpretation:** workload and behaviour are observed, not
   experimentally assigned. Report association and temporal order only.

## H. Limitations

- Six weekly occasions provide a short longitudinal window; slopes and
  apparent transitions are exploratory summaries, not evidence of durable
  change.
- There are 100 complete trajectories and one trajectory missing Week 2.
  Other item-level missingness remains and may affect indicator availability.
- Hours, prompt counts, workload, productivity, and methods are
  self-reported. The dataset does not include verified study logs, grades,
  learning gains, retention, or AI-output quality.
- AI-assisted and independent hours do not describe every possible study
  mode. Their shares use only those two reported hour fields.
- Prompt counts and purposes do not establish whether prompts were useful,
  whether responses were verified, or whether learning occurred. Raw prompt
  examples are not part of the analytical dataset.
- Week 1 asks about follow-up-prompt frequency, whereas Weeks 2–6 ask for
  agreement with a weekly-behaviour statement. This is a measurement
  discontinuity and limits direct change comparisons for that item.
- The main learning activity is a single reported category; study methods
  are multi-select. Neither measures time spent or mastery.
- Workload/productivity ratings are self-reported ordinal categories.
- The available variables support only limited SRL-related interpretation;
  they do not measure the complete SRL framework.
- Provisional categories and recommendations have no established predictive,
  educational, or clinical validity. They must not be used to rank, penalise,
  or diagnose students.

## I. What six weeks now make evaluable

Compared with a shorter collection window, six planned observations make it
possible to evaluate, subject to item-level coverage:

- first-observed versus latest-observed study allocation and endpoint change;
- observed weekly changes, direction reversals, and repeated states;
- short-series descriptive slopes when the minimum evidence rule is met;
- within-participant variability and extrema across more than two occasions;
- transitions in reported prompt behaviour, workload, productivity,
  activities, and study methods;
- whether workload reports co-occur with study-pattern changes over time;
- whether provisional multidimensional profiles are interpretable and
  stable under sensitivity checks; and
- whether a later next-week prediction study is feasible against simple
  baselines with participant-aware, forward-time validation.

Six weeks do **not** by themselves establish causation, learning effectiveness,
long-term effects, complete SRL, or that any proposed pattern category occurs.
Pattern states remain descriptive and provisional; they are not validated
student types. Cohort distributions are suppressed when any displayed group
contains fewer than five participants.

## J. Implemented pattern-evolution analysis

The rule-based analysis reads only the verified canonical weekly file and
produces the following private research outputs:

- `component3_weekly_behavior_profiles.csv`: one row per observed
  participant-week, with weekly features, descriptive state, explanation, and
  exact-adjacent-week changes.
- `component3_participant_pattern_evolution.json`: chronological weekly
  states and evidence, including explicit unobserved calendar-week slots.
- `component3_participant_pattern_transitions.csv`: changes between
  consecutive, classifiable states; a move from “Insufficient Evidence” is
  not counted as a behavioural transition.
- `component3_participant_overall_profiles.csv`: one longitudinal summary per
  participant, with coverage, endpoint summaries, category frequencies,
  changes, and limitations.
- `cohort_pattern_evolution.json`: privacy-protected weekly and overall
  distributions only; participant codes and individual records are excluded.
- `ml_rule_pattern_comparison.json`: measured aggregate agreement with the
  separately labelled exploratory ML assignments; small contingency cells are
  suppressed.

The implementation uses only exact adjacent calendar-week pairs for weekly
changes. Missing responses and weeks remain missing; no transition bridges a
gap. Numeric linear slopes require the existing minimum of four observed
values across four distinct weeks. Ordinal workload, productivity, and prompt
detail are summarized as categories without treating category steps as equal
intervals. Week 1 follow-up prompting is kept separate from the Week 2–6
agreement measure.

Substantial numeric changes use the existing empirical rule: an absolute
change must exceed the metric's prefix-specific Q3 + 1.5 × IQR reference, with
at least 20 reference pairs. This is a dataset-relative descriptive fence,
not an educational threshold. “Balanced and Consistent” means both study
modes are observed and available empirical comparisons show no substantial
share change; it does not mean a 50/50 split.

The evidence-level labels (“Insufficient”, “Limited”, “Moderate”, and
“Stronger Evidence”) describe observation coverage, directional consistency,
change magnitude under the empirical fence, and corroboration. They are not
probabilities. The K-Means assignments remain “Exploratory ML Pattern
Discovery” and are never substituted for the individual longitudinal states.
No participant-level recommendations have been generated from the REAL
dataset.

## K. Longitudinal recommendation engine (research stage)

The separate `generate_longitudinal_recommendations` service consumes one
participant-level profile from `participant_pattern_evolution`. It reads only
the profile's observed weekly values, derived summaries, week-aligned changes,
and descriptive pattern states. It does not read participant references,
demographics, raw prompt content, or exploratory ML cluster assignments. This
research-stage rule set is separate from the progressive student-facing engine
documented in section M. Neither engine accesses the REAL research dataset or
exploratory ML assignments through the student analysis request.

The engine applies seven deterministic, inspectable rules:

| Rule | Evidence required |
|---|---|
| Increasing AI-assisted study | Latest state is “AI-Assisted Study Increasing”; AI share consistently increases and independent share consistently decreases, with at least four valid observations and at least two exact adjacent-week changes in each. AI Study Hours or Prompt Frequency must also show a consistent increase over at least four valid observations. The share complement limitation is shown. |
| Increasing prompt frequency | At least four valid prompt-frequency observations, a consistent positive direction, at least two exact adjacent-week increases, an empirical substantial increase, and a prompt-supported longitudinal state. |
| Variable total study time | Latest state is “Inconsistent Study Behaviour”, Total Study Hours supports that state, and its observed adjacent-week history has at least two direction reversals with at least four valid observations. |
| Workload-associated change | Workload increases on an exact adjacent-week pair, alongside either an empirically substantial study/prompt change or a perceived-productivity category change on the same pair. The text explicitly says this is not causal evidence. |
| Stable balanced study behaviour | Latest state is “Balanced and Consistent” and both study-share indicators have at least four valid observations. “Balanced” is descriptive; no 50% target is used. |
| Increasing independent study | Latest state is “Independent Study Increasing”; independent hours and share both have consistent positive trends over at least four valid observations. |
| Changing study behaviour | “Study Behaviour Changing” states include empirical substantial changes across at least two distinct exact adjacent-week intervals and at least Moderate Evidence. |

These are optional, evidence-linked actions, not judgements or diagnoses.
Every returned item includes the observed indicators and weeks, an
observation-based explanation, evidence level, rule trigger, ranking
information, available one-at-a-time next-week goals, and limitations. This
separate research-stage engine returns no more than three items. Its
Moderate-Evidence gate remains specific to the seven rules above; it is not a
gate applied to the progressive student-facing engine. An incomplete
trajectory is never completed or imputed; its missing weeks are named and
evidence is capped at Moderate.

The returned goals are optional and are validated against the goal options
for the selected recommendation. `RecommendationFeedbackStore` persists only
the recommendation identifier, one of “Helpful”, “Somewhat helpful”, or “Not
helpful”, an optional offered goal, and a timestamp in a separately supplied
SQLite database. The store accepts no participant code, research observation,
cluster, or free-text feedback. Free-text feedback remains disabled because
no applicable research/ethics approval or collection protocol was found in
the repository. Feedback is not linked to REAL observations, and no feedback
has been collected or generated for REAL participants.

No aggregate feedback report or instructor endpoint is implemented. If
aggregate feedback is later approved, `privacy_protect_feedback_group_counts`
withholds the entire aggregate when any non-empty group has fewer than five
distinct participants; the helper does not aggregate feedback events itself.
Recommendation feedback is not connected to the student analysis endpoint.

## L. Submitted-record student analysis service

The existing `POST /api/component3/student/analyze` route reuses the
student-scoped analysis service. It accepts a `records` array only, rejects
additional profile-lookup fields, and validates that submitted records belong
to exactly one participant with no duplicate study weeks. The service uses
only those submitted records; it does not query cohort or canonical research
data, persist the request, or use it for model training.

The response includes:

- **Data coverage:** observed and missing weeks, observation count,
  completeness, missing item counts, and zero-study weeks.
- **Study summary:** observed weekly timeline and eligible first/latest
  values, endpoint changes, descriptive numeric trends, category counts,
  and explicit reasons when a numeric trend is not calculated.
- **Observed pattern and explanation:** current and overall descriptive
  pattern, transitions where supported, evidence level, indicators, observed
  values, and weeks used.
- **Recommendations:** zero to three optional outputs from the progressive
  student recommendation engine. Supported Week 01 indicators can produce a
  baseline recommendation before a longitudinal pattern is assignable. Each
  output contains its action, rationale, indicators, observed values and
  supporting weeks, evidence level, and limitations. If no candidate's
  requirements are met, the response asks for more useful weekly information
  instead of inserting a generic recommendation.
- **Limitations:** missingness, insufficient evidence, self-report and
  observational boundaries, and the lack of a validated educational outcome.

Missing calendar weeks remain explicit timeline slots with no values, and no
changes bridge across a gap. Missing item responses remain missing. Shares
are undefined for zero-total-study weeks. Follow-up prompting retains its
Week 1 frequency versus Weeks 2–6 agreement distinction. Since a single
student's request cannot provide the 20 reference pairs required by the
existing cohort-relative substantial-change fence, threshold-dependent
pattern states and recommendations may be unavailable.

The response omits participant codes and direct identifiers, raw prompt
content, cohort records, and individual ML cluster assignments. The existing
registered-model next-week prediction remains a separate legacy response
field when available; it does not contribute to the longitudinal pattern or
recommendation. No model is retrained. The current browser workflow filters
records by its selected participant before submission, but the application
has no server-authenticated session or identity-to-record authorization
mechanism. The endpoint therefore limits analysis to the submitted
single-participant records but cannot prove ownership; this is a prototype
privacy limitation, not an authorization guarantee.

## M. Progressive student recommendation engine

The dedicated `generate_student_recommendations` engine serves the existing
submitted-record analysis route. It consumes only that request's
`chronological_weeks`, observed values, pattern-state descriptions, and
missing-week list. It does not query canonical research data, cohort records,
participant profiles, direct identifiers, raw prompts, or ML assignments.
Exploratory clustering is not an input, ranking signal, fallback, or reason
for any student recommendation.

### Baseline-to-longitudinal progression

- With one observed week, the service can return a **baseline profile** and
  recommendations supported by directly reported indicators. It labels these
  “Baseline Evidence”; it does not claim a trend or assign a longitudinal
  pattern from one observation.
- As weeks are added, the current profile describes the latest observation,
  keeps the first observed value as a baseline, and reports changes only for
  actual consecutive observed weeks. It does not interpolate, impute, bridge
  gaps, or calculate a slope from two or three weeks.
- Missing optional responses remain unavailable. A missing value cannot
  trigger a rule. Verification behaviour is explicitly reported as
  unmeasured, not inferred from prompt detail, prompt purpose, or AI share.
- Pattern evidence and recommendation evidence are independent: an
  “Insufficient Evidence” pattern can coexist with a recommendation supported
  by a directly reported Week 01 indicator.

### Inspectable recommendation catalogue

The catalogue contains nine deterministic candidates:

1. **Try an independent-first approach:** an AI-assisted share greater than
   the independent share must be accompanied by either a low self-rated
   prompt-detail response (1–2 on the questionnaire scale) or a report of
   low perceived productivity. The share comparison alone never labels the
   behaviour as bad and never triggers this suggestion. The explanation shows
   both the study-share values and the corroborating self-report, and states
   that the co-occurrence does not establish cause.
2. **Build on an independent-study approach:** the latest observed study
   shares show a larger independent share; its language does not suggest that
   the student should increase AI use.
3. **Match study methods to the task:** equal observed shares or an existing
   descriptive “Balanced and Consistent” state. No arbitrary balance band or
   ideal target is used.
4. **Review a repeated AI-share change:** requires at least two actual,
   same-direction adjacent-week increases. One isolated change or an
   endpoint comparison across a missing week is insufficient.
5. **Plan a high-workload week:** requires an explicitly reported “High”
   workload category; any study-time comparison is shown only for an
   adjacent observed pair and is not described as causal.
6. **Reflect on perceived productivity:** requires a reported
   “Very unproductive” or “Somewhat unproductive” category. The wording
   identifies this as the student's self-rating, not an objective outcome.
7. **Try a more specific prompt:** requires a prompt-detail self-rating of
   1 or 2 out of 5; it is not an independent prompt-quality assessment.
8. **Use AI for focused feedback:** requires reported AI-assisted study hours
   or academic prompt activity. It does not assume the existing use is
   ineffective or that verification is deficient.
9. **Add a retrieval-practice step:** requires a reported revision activity,
   relevant prompt purpose, or listed practice method.

The corresponding `student_recommendation_knowledge_base()` metadata exposes
each candidate's raw variables, supporting indicators, longitudinal
indicators, eligibility requirements, contraindications, and explanation
template for inspection. Candidate selection and displayed evidence use the
same underlying observed values.

### Ranking, evidence, and recommendation memory

The engine's documented deterministic ranking score is:

> 2 × directly matched primary signal + 1 per distinct corroborating
> dimension + 1 per repeated same-direction adjacent-week change (maximum 2).

Ties use stated priority and stable catalogue order. Selection is capped at
three recommendations and one recommendation per focus dimension.
Unsupported candidates are omitted instead of filling the display limit.
Scores only rank eligible candidates; they are not student scores, risk
scores, or probabilities.

Each recommendation includes its action, rationale, raw observed evidence
values, indicator names, supporting week labels, evidence level, requirements,
and limitations. Evidence-level labels reflect the number of supporting
observations and are not probabilities. Only evidence weeks actually present
in the submitted records are eligible for display. Empty values are omitted
from evidence and remain missing in coverage summaries.

Recommendation memory reconstructed by the service records the first and
last observed weeks in which each candidate was supported, whether it remains
relevant, and whether its underlying values changed. It cannot prove that a
student saw or acted on a suggestion. The browser separately stores local
“first shown” / “last shown” events and optional feedback/action-status
responses in its local storage. These browser entries are not REAL research
observations and are not sent to the student analysis endpoint. They are
prototype interaction records, not validated evidence of recommendation
effectiveness. Optional next-week goals are selected from the chosen
recommendation's own goal options; no goal is mandatory.

No causal conclusions are drawn from a later change in the student's
self-reported study indicators. Before educational usefulness or outcomes
are claimed, the catalogue, ranking, evidence thresholds, student
comprehension, and follow-up measures require separate research and ethics
review.
