# Component 3 Clustering Feature Specification

## Status

This specification describes the first research-only six-week clustering
experiment. It does not expose clusters or recommendations to students and
does not assign positive or negative labels to participants.

## Primary unit

The clustering unit is **one participant**. The primary input is
`component3_participant_longitudinal_features.csv`: one row per
`participant_reference`, with one longitudinal feature vector representing
observed six-week behaviour.

The experiment does not cluster:

- 605 weekly student-week observations
- 503 adjacent-week transition observations
- participant identifiers
- demographic fields
- timestamps
- raw/free-text prompt content

The 101 participants are first restricted to complete six-week trajectories
(100), then complete-case filtered across the exact feature vector below.
The REAL-data run included 98 participants after feature-quality filtering.
The two exclusions had missing values in one or more of the 20 pre-specified
clustering features. No missing value was imputed.

## Exact clustering feature vector

| Feature | Meaning | Source weeks | Data type | Used in clustering? | Reason |
|---|---|---|---|---|---|
| `ai_study_share_week_01` | AI-assisted share of recorded study hours in Week 1 | 1 | numeric | Yes | Week 1 study-share endpoint |
| `ai_study_share_week_06` | AI-assisted share of recorded study hours in Week 6 | 6 | numeric | Yes | Week 6 study-share endpoint |
| `ai_study_share_first_to_last_change` | Week 6 minus Week 1 AI study share | 1 and 6 | percentage points | Yes | Overall AI-share direction and magnitude |
| `ai_study_share_mean` | Participant mean AI study share | 1-6 | numeric | Yes | Overall AI-share level |
| `ai_study_share_standard_deviation` | Participant variability of AI study share | 1-6 | numeric | Yes | Within-participant variability |
| `ai_study_share_linear_slope_per_week` | Descriptive AI study-share slope | 1-6 | percentage points/week | Yes | Coarse linear direction |
| `independent_study_share_week_01` | Independent share of recorded study hours in Week 1 | 1 | numeric | Yes | Independent-study Week 1 endpoint |
| `independent_study_share_week_06` | Independent share of recorded study hours in Week 6 | 6 | numeric | Yes | Independent-study Week 6 endpoint |
| `independent_study_share_first_to_last_change` | Week 6 minus Week 1 independent share | 1 and 6 | percentage points | Yes | Overall independent-share direction |
| `independent_study_share_mean` | Participant mean independent study share | 1-6 | numeric | Yes | Overall independent-study level |
| `independent_study_share_standard_deviation` | Participant variability of independent share | 1-6 | numeric | Yes | Within-participant variability |
| `independent_study_share_linear_slope_per_week` | Descriptive independent-share slope | 1-6 | percentage points/week | Yes | Coarse linear direction |
| `prompt_frequency_week_01` | Reported academic prompt count in Week 1 | 1 | numeric | Yes | Prompt-frequency Week 1 endpoint |
| `prompt_frequency_week_06` | Reported academic prompt count in Week 6 | 6 | numeric | Yes | Prompt-frequency Week 6 endpoint |
| `prompt_frequency_first_to_last_change` | Week 6 minus Week 1 prompt count | 1 and 6 | prompts/week change | Yes | Overall prompt-frequency direction |
| `prompt_frequency_mean` | Participant mean prompt count | 1-6 | numeric | Yes | Overall prompt frequency |
| `prompt_frequency_standard_deviation` | Participant variability of prompt count | 1-6 | numeric | Yes | Prompt-behaviour variability |
| `prompt_frequency_linear_slope_per_week` | Descriptive prompt-count slope | 1-6 | prompts/week | Yes | Coarse prompt-direction summary |
| `total_study_hours_mean` | Participant mean total recorded study hours | 1-6 | numeric | Yes | Overall reported study volume |
| `total_study_hours_standard_deviation` | Participant variability of total study hours | 1-6 | numeric | Yes | Study-volume variability |

## Explicitly excluded fields

| Field class | Examples | Reason excluded |
|---|---|---|
| Identifier | `participant_reference` | No participant code is an ML feature |
| Weekly observations | 605 canonical participant-week rows | Repeated observations are not independent clustering observations |
| Transition observations | 503 adjacent-week pair rows | They describe edges, not the primary complete participant vector |
| Demographics | Any direct or demographic identifier | Not present in clustering data or model inputs |
| Timestamps | Email, name, raw ID, source timestamps | Direct identifiers and timestamps are excluded |
| Free text | Raw prompt examples or typed prompt content | Not present in the analytical dataset |
| Profile categories | Learning activity and prompt-purpose distributions | Reserved for post-clustering descriptive profiles, not the first numeric vector |

## Preprocessing

- Restrict to complete six-week trajectories.
- Restrict to participants with all 20 vector values.
- Scale every numeric feature with `StandardScaler`.
- No missing-value imputation.
- Use random seed 42.
- Evaluate K-Means, Hierarchical Clustering, and Gaussian Mixture for
  cluster counts 2, 3, 4, and 5.

## Stability gate

A candidate requires:

- Silhouette Score at least 0.20.
- Minimum cluster size at least 10% of included participants.
- Mean repeated-fit stability, measured by adjusted Rand index, at least 0.75.
- Valid Davies-Bouldin Index.

A candidate does not override research-team interpretation or student-facing
release requirements. If no candidate satisfies the gate, report:

> “No sufficiently stable behavioural grouping was identified.”

## Interpretive boundary

Clusters describe observed longitudinal feature profiles only. They do not
diagnose students, assign good/bad status, imply learning quality, or establish
causality. Exploratory assignments require research-team approval before any
student-facing use.

## Robustness and sensitivity status

The REAL-data robustness report is research-only and is saved as
`reports/component3/clustering_robustness.json`. It reports feature
contribution, AI/independent-share dominance, feature-group sensitivity,
algorithm sensitivity, cluster-count sensitivity, seed stability, and
cluster-profile stability.

The current evidence does not support validated student-pattern
classification. In particular, removing all AI and independent study-share
features reduces agreement with the original K-Means K=2 solution to ARI
0.292, while prompt-only and consistency-only solutions do not reproduce the
original grouping. Cluster K=2 may remain in further exploratory research only
as a K-Means research configuration; it is not approved for student-facing use.