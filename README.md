# Psychometric Learning Analytics Framework

## Research Project – J26-DS-310

![Research Area](https://img.shields.io/badge/Research-Data%20Science-blue)
![Domain](https://img.shields.io/badge/Domain-Educational%20Data%20Mining-green)
![AI](https://img.shields.io/badge/Focus-Generative%20AI-orange)
![Status](https://img.shields.io/badge/Status-Integrated%20Research%20Platform-brightgreen)
![Dev Branch](https://img.shields.io/badge/Dev%20Branch-it23426580-blueviolet)

---

## Project Overview

The **Psychometric Learning Analytics Framework (J26-DS-310)** is an academic research platform developed at the Sri Lanka Institute of Information Technology (SLIIT) Centre of Excellence in Artificial Intelligence (CoEAI). The project investigates the multifaceted behavioral, psychometric, and cognitive impacts of Generative AI (GenAI) tool adoption among undergraduate university students.

The framework integrates four complementary research streams into a unified analytics dashboard:
1. **Component 1 (Cognitive Offloading Risk):** Explainable machine learning model evaluating the risk of cognitive offloading using observable behavioral habits and LinearSHAP attributions.
2. **Component 2 (Algorithmic Trust & Verification):** Structural Equation Modeling (SEM) and Confirmatory Factor Analysis (CFA) exploring psychological pathways between trust, verification, and dependence.
3. **Component 3 (Longitudinal Study Patterns):** Time-series tracking of weekly GenAI vs. independent study time allocation and prompt interaction habits across multi-week academic periods.
4. **Component 4 (Cognitive Engagement & Retention):** Counterbalanced experimental evaluation of conceptual knowledge retention and psychological ownership comparing GenAI-assisted and brain-only writing conditions.

---

## Framework Integration Principle: Complementary Evidence

> ℹ️ **Integration Principle:** The framework integrates component findings as **complementary evidence** rather than mathematically collapsing them into a single aggregated score or cross-component prediction matrix. Each component addresses a distinct research question, and their outputs are interpreted holistically side-by-side on the dashboard (`/dashboard` and `/framework`).

---

## Four Research Components & Current Implementation Status

| Component | Focus Area | Methodology / Technology | Current Implementation Status | Owner |
|---|---|---|---|---|
| **Component 1** | Explainable Cognitive Offloading Risk Prediction | Thresholded Ridge regression, Linear SHAP, scikit-learn 1.7.1 | The [central research profile](#component-1-pp2-demo) defaults to V5. Standard startup and WSGI keep V4. Both use the same 20 questions and four sections. | IT23426580 (Thisayuru E.L.H.) |
| **Component 2** | Algorithmic Trust & Verification Analysis | Confirmatory Factor Analysis (CFA), Structural Equation Modelling (SEM), R / lavaan | **Prototype Workflow & UI Implemented** (`/component2/`): Interactive latent construct explorer, path diagrams, specification API, and R/lavaan result gateway. | IT23217904 (Kumari A.M.W.P.G.S.R.) |
| **Component 3** | Longitudinal Study Pattern Analytics | Time-Series Analytics, Weekly Diary Tracking, openpyxl, Pandas | **Analytics & Chart Engine Implemented** (`/component3/`): Multi-week diary data consolidation, prompt frequency breakdown, study-share shifts, and browser-local preview storage. | IT23426344 (Dissanayake H.M.S.U.) |
| **Component 4** | Cognitive Engagement & Learning Retention | Controlled Counterbalanced Experiments, NLP Analysis, Lexical Metrics | **Experimental Protocol Implemented** (`/component4/`): Counterbalanced Condition A (Brain-only) vs. Condition B (GenAI-assisted) validation workflow, session metadata validation, and retention comparison structure. | IT23155220 (Sathsara G.L.H.G.) |

---

## Component 1 — Interactive Self-Reflection & Explainability

Component 1 has been developed as an engaging, student-friendly self-reflection interface to help university students examine their Generative AI study habits, maintain cognitive agency, and avoid over-reliance.

### 1. Interactive Assessment Flow
- **4-Step Wizard:**
  - **Step 1 — Usage Habits & Academic Context:** Degree faculty, study year, age bracket, AI usage frequency, weekly study time, and AI tools utilized.
  - **Step 2 — Academic Task Delegation & Content Use:** Delegation frequency of assignments (Q20), direct unedited copying (Q1), cognitive review effort (Q22), and delegated task types.
  - **Step 3 — Verification & Critical Thinking:** External source verification (Q2), coursework cross-referencing (Q3), calculation/code accuracy checking (Q4), understanding reasoning (Q5), and personal synthesis (Q6).
  - **Step 4 — Independent Learning & Trust in AI:** First-principles problem-solving attempts (Q7), confidence without AI (Q8), assistant vs. replacement mindset (Q9), belief in AI accuracy (Q30), and trust in AI guidance (Q33).
- **Zero Default Preselection:** All questionnaire inputs initially load completely unselected, ensuring that students make active, conscious choices without prefilled bias.
- **Visual Progress & Validation:** Dynamic step progress bar (`25%` to `100%`), step pills with active and completed states, required question validation with clear alert banners, and answer preservation across backward/forward navigation.
- The built-in Low, Medium and High profiles demonstrate the interface without using private responses.

### 2. Live Explainable Prediction Engine
- The unrounded score determines **Low**, **Medium** or **High** risk using the original cutoffs.
- **Continuous Latent Score:** Latent score on the $1.000–5.000$ construct scale displayed with a visual 3-zone spectrum bar and precise placement marker.
- Both Ridge models estimate three probabilities from Gaussian residuals. V4 uses a residual standard deviation of 0.5588 and V5 uses 0.6201. Confidence is the probability of the issued category, which can differ from the largest probability.
- **Two-Column LinearSHAP Explanations:** Exact mathematical attribution ($\phi_j = \beta_j \times (x_j - \bar{x}_j)$) categorizes features into:
  - 🛡️ **Habits Protecting Cognitive Autonomy** (mitigating risk contributions).
  - ⚠️ **Habits Increasing Offloading Risk** (elevating risk contributions).
- **Actionable Study Strategies:** Tailored cognitive tips providing practical learning strategies to maintain independent mastery.

---

## Component 1 — Preliminary Version 4 Model Architecture & Benchmarks

The default V4 model used a preliminary cohort of 375 submissions. Its 75-record holdout was examined during development. These historical results and the [V4 audit](component1_streamlit_v4/reports/FINAL_VALIDATION_AND_DEPLOYMENT_REPORT.md) describe V4 only. V5 training is complete. Independent predictive validation remains outstanding.

### Champion Architecture (Preliminary Version 4)
- **Model:** Calibrated Thresholded Ridge Regressor (Ordinal, $\alpha = 30.0$)
- **Deployment Artifacts (Config-Overridable via `COMPONENT1_*_PATH`):**
  - Primary Model: [`models/thresholded_ridge_v4.joblib`](models/thresholded_ridge_v4.joblib)
  - Continuous Regressor: [`models/continuous_regressor_v4.joblib`](models/continuous_regressor_v4.joblib)
  - Metadata & Medians: [`models/pipeline_metadata_v4.json`](models/pipeline_metadata_v4.json)
- **Feature Space:** Exactly **68** deployed predictor features (`17` directly collected numeric items + `22` purely UI-engineered features + `27` fixed training-median features + `2` partially imputed hybrid engineered features).
- **Zero Target Leakage:** All 6 Section E cognitive offloading construct items (`Q10–Q15`), target variables `co_score` / `co_risk`, Section G AI dependence items (`Q34–Q38`), survey identifiers, and personal information are strictly excluded from the predictor space.

### Preliminary Empirical Validation Performance ($N = 375$ Cohort)
- **Blind Training-Only Cross-Validation (Primary Selection Protocol — $N=300$, 5×5 Repeated Stratified CV):**
  - **Deployed 68-Feature Model:** CV Accuracy **$53.93\% \pm 6.11\%$**, CV Macro-F1 **$0.5419 \pm 0.0610$**, Medium-Risk Recall **$58.58\%$**, CV ROC-AUC **$0.7315$**, CV Log-Loss **$0.9600$**
  - **Compact 51-Feature Ablation Reference:** CV Accuracy **$54.67\% \pm 6.02\%$**, CV Macro-F1 **$0.5495 \pm 0.0619$**, Medium-Risk Recall **$59.78\%$**, CV ROC-AUC **$0.7355$**, CV Log-Loss **$0.9376$**
- **Full-Sample Exploratory Cross-Validation ($N=375$, 5×5 Repeated Stratified CV in `train_model_v4.py`):**
  - **68 Features:** CV Accuracy **$56.00\% \pm 5.85\%$**, CV Macro-F1 **$0.5643 \pm 0.0597$**, CV ROC-AUC **$0.7508$**, CV Log-Loss **$0.9271$** *(Compact 51 features: $56.64\%$ Acc, $0.5711$ Macro-F1)*
- **Continuous Latent Construct Signal ($N=75$ Holdout):**
  - **Variance Explained ($R^2$):** **$0.4459$** ($44.59\%$ continuous construct variance explained)
  - **RMSE:** **$0.5779$** (on 1.0–5.0 Likert construct scale) | **MAE:** **$0.4578$**
  - **Effect Size:** Cohen's **$f^2 = 0.8048$** (large effect size in behavioral research)
- **Historical Exposed Holdout Benchmark ($N=75$, `random_state=42`):**
  - **Full 68-Feature Vector:** Accuracy **$57.33\%$**, Macro-F1 **$0.5815$**, High-Risk Recall **$50.00\%$**, ROC-AUC **$0.7576$**, Log-Loss **$0.8803$**
  - **20-Input Web UI (Pre-Fix Audit Baseline):** Accuracy $54.67\%$, Macro-F1 $0.5457$, High Recall $40.91\%$, 68-feature agreement $88.00\%$
  - **20-Input Web UI (Post-Fix Verified):** Accuracy **$57.33\%$**, Macro-F1 **$0.5796$**, Medium Recall **$80.77\%$**, High Recall **$50.00\%$** (`100%` precision), 68-feature agreement **$90.67\%$**
- **Decision Cutoffs (Empirical Sample Tertiles):**
  - **Low Risk:** Continuous Score $\le 2.667$
  - **Medium Risk:** Continuous Score $> 2.667$ and $\le 3.500$
  - **High Risk:** Continuous Score $> 3.500$

### Benchmark and reference provenance

- The deployed estimator uses 68 features. The shipped metadata's training-only CV accuracy of 54.67% and Macro-F1 of 0.5495 describe the compact 51-feature ablation. The corresponding full-model results are 53.93% and 0.5419.
- The shipped metadata records historical holdout log-loss of 0.8776. The reconciled audit reports 0.8803 for the full 68-feature replay and 0.9057 for the 20-input replay. The exact source of the 0.0027 difference between the full-model values remains unverified. Use the reconciled audit values when reporting these comparisons. [Historical error analysis](component1_streamlit_v4/reports/UI_20_INPUT_HISTORICAL_ERROR_ANALYSIS.md) · [PP2 metric reconciliation](component1_streamlit_v4/progress_evaluation/PP2_SECURITY_PRIVACY_AND_VIVA_GUIDE.md)
- The active metadata supplies the imputation medians and LinearSHAP background means. The binary-feature means are consistent with the 375-record cohort. The exact source split for these values and the imputation medians remains to be verified against the private reproducibility records.
- High-Risk recall was 50.00% on the exposed holdout. The 20-input figures come from replaying browser-shaped payloads through inference. Student usability testing and independent validation remain separate pending activities.

### Component 1 model integration and rollback

| Architecture | Availability | Prediction and explanation |
|---|---|---|
| V4 thresholded Ridge and compatible thresholded regressors | The tracked V4 triplet is the default. Approved compatible candidates can use the existing artifact path overrides. | A continuous 1–5 score, a thresholded risk category, and calibrated class probabilities. Exact LinearSHAP contributions are in score points. |
| V5 thresholded Ridge, 44 features, α = 64 | Default in the central app’s explicit local research profile. Requires the verified private model and manifest. | The same 20 answers produce a score and three probabilities. Signed linear SHAP contributions explain the raw score. |
| Sigmoid-calibrated cumulative logistic | Explicit Flask testing instances only, using a private, checksummed software-fixture package. | An ordered risk category with calibrated class probabilities. Permutation SHAP contributions are in percentage points of High-Risk probability. The continuous score is `null`. |

For local fixture verification, load the package with `OrdinalFixtureAdapter.from_package` and its trusted manifest SHA-256, then pass the adapter to `create_app("testing", component1_test_adapter=adapter)`. The displayed category follows the ordinal estimator's native decision. The probability bars use its calibrated probabilities. An ordinary app instance uses the default model loading path. The runtime Ridge loader rejects labelled fixture artifacts.

To roll back an isolated fixture test, create a fresh app without the test adapter. To roll back an approved thresholded regression candidate, clear all three `COMPONENT1_*_PATH` overrides and restart the app. Future integration requires a matched artifact set, the existing questionnaire feature contract, model-specific score and explanation semantics, research approval, and independent participant-data validation. Fixture results verify software behavior only.

### V5 internal research results

The anonymous evaluation used 376 of 380 retained submissions. Four had only unsupported choices in a required checkbox field. All 376 valid assessments received a prediction. The original mean of survey Q10–Q15 remained the outcome. Five grouped outer folds evaluated predictions, with five inner folds for tuning and selection.

| Internal estimate | Accuracy | Macro precision | Macro recall | Macro F1 | Macro ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Ridge family with 44 features and fold-specific tuning | 57.18% | 62.30% | 56.92% | 57.55% | 0.7472 |
| Entire nested model-selection procedure | 53.99% | 54.54% | 54.14% | 54.28% | 0.7191 |

Use the second row for claims about the selection procedure. The first row is exploratory after comparing 33 configurations. The 41-feature Ridge tied the 44-feature Ridge on accuracy and macro F1. The full-development search selected 44 features and α = 64. V6 did not establish an improvement. The saved refit has no independent evaluation. Anonymous submissions may include repeat participation, and the collection pattern for 298 submissions remains unresolved.

The frozen V4 website model scored 52.93% accuracy on the same 376 inputs. V4 had trained on 295 of those submissions and previously examined 75 more. This retrospective comparison cannot establish independent superiority. The original V4 holdout figure above used its historical faculty coding.

### V7 internal comparison

[The V7 study](docs/architecture.md#v7-internal-evaluation) reused the same 376 submissions and grouped folds. The best V7 family by macro F1 was the probability blend (56.38% accuracy, 56.84% macro F1). The full V7 selection procedure reached 52.13% accuracy and 52.83% macro F1. All valid inputs received a prediction. V7 did not meet the replacement criteria or the 90% performance objectives.

The central application defaults to V5 Ridge with `--research` and V4 otherwise. The [V8 paired study](docs/architecture.md#v8-predictive-feasibility) found no reliable gain from extra survey information or knowledge distillation. Neither V7 nor V8 is registered for inference. Independent validation and deployment approval are outstanding.

The [V9 measurement investigation](docs/architecture.md#v9-reference-measurement) found consistent reference items but limited item-specific alignment with the 20 website answers. V5 made 112 of its 161 errors outside totals where one rating point could change the class. The 90% objective remains open. With future approval, repeat the unchanged six items to measure stability and test whether independently scored unaided recall or rejection of incorrect AI advice adds information before prediction. Use consented linkage and an unseen cohort for comparison with frozen V5. No new measurement or training was introduced.

### Separate prospective workflow for a linked, reserved cohort

The following procedure applies to a future study with reliable linkage. The anonymous V5 analysis used the [standalone internal-validation workflow](component1_streamlit_v4/scripts/anonymous_v5/).

1. Assign stable pseudonymous `study_id` values across all cohorts. Maintain a private historical roster of every previously examined respondent. Have the evaluation custodian keep the untouched 27-column assessment cohort and its one-column `study_id` roster separate from development. Use the [blank cohort template](component1_streamlit_v4/progress_evaluation/independent_cohort_template.csv) for reserved assessment records.
2. Before fitting, the custodian runs [`evaluate_candidate.py reserve`](component1_streamlit_v4/scripts/evaluate_candidate.py) with `--input`, `--reserved-roster`, `--cohort-key-file`, `--out-manifest`, and `--confirm-untouched`. Use the same private key file of at least 32 random bytes throughout. The training operator receives only the blinded reservation manifest.
3. Use [`run_final_training_pipeline.py`](component1_streamlit_v4/scripts/run_final_training_pipeline.py) with `--input`, `--historical-roster`, `--reservation-manifest`, `--cohort-key-file`, and a new `--output-dir` outside the repository. The new development input can be a prepared CSV with `study_id`, `consent`, the 68 named features, and `co_score`. An Excel input requires `--forms-schema`, a reviewed JSON mapping of canonical fields to exact Forms headers, including `study_id`, `submission_id`, and `consent`, plus declared ignored headers. Use `--historical-development` and, where needed, `--historical-forms-schema` to include eligible historical records. Keep the historical roster complete even when some records are excluded from training.
4. The runner rejects duplicate or overlapping identities and selects the exportable Ridge variant by development-only repeated-CV macro-F1. High-Risk recall, log-loss, and the smaller alpha break ties in that order. Other classifiers are reported as comparisons. The default preserves V4 cutoffs. Supervisor approval is required before choosing development-derived tertiles. Keep the staged artifact triplet, development manifest, and summary private.
5. Freeze the selected candidate before the custodian runs `evaluate_candidate.py evaluate` with the reserved `--input`, `--cohort-key-file`, `--reservation-manifest`, `--development-manifest`, `--candidate-model`, `--candidate-continuous-model`, `--candidate-metadata`, and private `--out-json`. It verifies cohort membership and artifact hashes, then compares the candidate and tracked V4 on the same 20 questionnaire inputs. The aggregate report covers class performance, calibration, continuous error, and LinearSHAP checks. A separate [independent cohort evaluator](component1_streamlit_v4/scripts/evaluate_independent_cohort.py) remains available for prospective independent validation.
6. After approval, stage the matched candidate artifact triplet with `COMPONENT1_MODEL_PATH`, `COMPONENT1_CONTINUOUS_MODEL_PATH`, and `COMPONENT1_METADATA_PATH`. Verify its displayed version, cutoffs, status endpoint, and questionnaire results. Clear all three overrides to restore the tracked V4 triplet. Use these scripts for prospective work and the historical replay for the archival 75-record benchmark.

---

## Technology Stack

- **Runtime:** Python 3.11 – 3.13 (Verified on Python 3.13.3 macOS/ARM64)
- **Web Framework:** Flask 3.1.0 with Jinja2 and Werkzeug
- **Machine Learning & Inference:** scikit-learn 1.7.1 (pinned to match trained model serialization), joblib, NumPy, and SciPy
- **Data Processing & Analytics:** pandas and openpyxl
- **Production Server:** Gunicorn 26.2.0 (WSGI)
- **Testing:** pytest, installed separately from the runtime dependencies
- **Frontend:** Responsive Semantic HTML5, CSS3 Custom Properties (Design System), Vanilla JavaScript (No heavy frameworks)
- **Alternative Development Suite:** Streamlit (standalone interactive research app in `component1_streamlit_v4/`)

---

## Repository Structure

```
psychometric-learning-analytics-framework/
├── app.py                                # Local development entry point
├── wsgi.py                               # Production WSGI entry point
├── requirements.txt                      # Shared runtime dependencies (scikit-learn==1.7.1)
├── pytest.ini                            # Test configuration (testpaths = tests)
├── README.md                             # Project overview and instructions
├── .gitignore                            # Comprehensive ignore rules
│
├── app/                                  # Main Flask Web Application
│   ├── __init__.py                       # Application factory & security headers
│   ├── config.py                         # Dev, Testing, and Production configs
│   ├── routes/
│   │   ├── main.py                       # / and /dashboard routes
│   │   ├── framework.py                  # /framework/ and /api/framework/*
│   │   ├── component1.py                 # /component1/ and /api/component1/* (Active C1)
│   │   ├── component2.py                 # /component2/ and /api/component2/* (CFA/SEM)
│   │   ├── component3.py                 # /component3/ and /api/component3/* (Longitudinal)
│   │   └── component4.py                 # /component4/ and /api/component4/* (Retention)
│   ├── services/
│   │   ├── cognitive_offloading/         # Component 1 inference, validation, LinearSHAP
│   │   ├── sem_analysis/                 # Component 2 SEM status & result gateway
│   │   ├── longitudinal/                 # Component 3 data preparation & analysis
│   │   ├── retention/                    # Component 4 experimental session validation
│   │   └── framework/                    # Shared governance & status aggregation
│   ├── templates/                        # Jinja2 HTML templates
│   │   ├── base.html                     # Global shell & presentation-mode class
│   │   ├── dashboard.html                # Shared research overview dashboard
│   │   ├── framework.html                # Framework integration view
│   │   ├── components/                   # Component-specific templates (1-4)
│   │   ├── partials/                     # Header, footer, sidebar, empty states
│   │   └── errors/                       # Academic 404 & 500 error pages
│   └── static/                           # CSS stylesheets & client JavaScript
│       ├── css/                          # style.css, component1.css - component4.css
│       └── js/                           # main.js, component1.js - component4.js
│
├── models/                               # Deployed Version 4 Model Artifacts
│   ├── thresholded_ridge_v4.joblib       # Primary ordinal classifier
│   ├── continuous_regressor_v4.joblib    # Latent continuous regressor
│   └── pipeline_metadata_v4.json         # 68 feature names, means, medians, cuts
│
├── component1_streamlit_v4/              # Research tools and standalone Streamlit app
│   ├── requirements-pp2.txt              # Tested local Flask demo dependencies
│   ├── integration/                      # app_ui_v4.py, integration_service_v4.py
│   ├── models/                           # Full experiment candidate models
│   ├── notebooks/                        # model_training_v4.ipynb
│   ├── plots/                            # Calibration, ROC, SHAP waterfall/beeswarm plots
│   ├── progress_evaluation/              # Panel reports & executive summaries
│   ├── reports/                          # CV, test, and per-class evaluation CSVs
│   ├── scripts/                          # Historical tooling and cohort evaluation
│   │   └── anonymous_v5/                 # Browser features and private internal-validation runner
│   └── verification/                     # Model integrity & scenario verification suites
│
├── data/                                 # Research Data Directories (No PII Committed)
│   ├── raw/                              # Raw participant surveys (.gitkeep)
│   ├── processed/                        # Cleaned analytical datasets (.gitkeep)
│   └── demo/                             # Demo prototype records (.gitkeep)
│
├── docs/
│   └── architecture.md                   # Complete architectural specification
│
└── tests/                                # Automated test suites
    ├── conftest.py                       # Test client fixtures & env setup
    ├── test_app.py                       # Shared application & route tests (167 tests)
    ├── test_component1_v4_scenarios.py   # C1 eight regression scenarios (8 tests)
    ├── test_component1_v4_workflow.py    # C1 pipeline & LinearSHAP workflow (12 tests)
    ├── test_component1_validation_and_security.py # C1 faculty mapping, replacement/rollback, pipeline, security & cohort evaluator (25 tests)
    ├── test_component3_longitudinal_charts.py # C3 longitudinal chart analytics (17 tests)
    └── test_component4_retention.py      # C4 experimental retention tests (22 tests)
```

---

## Installation & Environment Setup

<a id="component-1-pp2-demo"></a>

### Central research profile and rollback

For the **four-component team demo**, use Git, 64-bit CPython 3.13 and the [pinned PP2 dependencies](component1_streamlit_v4/requirements-pp2.txt). The protected local profile defaults to V5 Ridge. This integration branch builds on [PR #13](https://github.com/itzcheh1ru/psychometric-learning-analytics-framework/pull/13). It retains the existing central UI while the component owners review their separate revisions.

```sh
git clone --branch codex/group-integration-j26-ds-310 --single-branch https://github.com/itzcheh1ru/psychometric-learning-analytics-framework.git
cd psychometric-learning-analytics-framework
```

Use your authorized **local** V5 directory in place of the example below. It needs two unmodified regular files, `candidate_manifest.json` and `candidate.joblib`. Keep both outside the checkout. The adapter verifies the manifest, feature source and model bytes before deserialization. A missing, linked or mismatched package stops V5 startup. The server needs no participant records, approval documents or training environment.

**macOS / Linux**

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r component1_streamlit_v4/requirements-pp2.txt
python -m pip check
export COMPONENT1_V5_PACKAGE="$HOME/Research/V5/run-001"
export COMPONENT1_V5_TEST_PACKAGE="$COMPONENT1_V5_PACKAGE"
python app.py --research --port 5001
```

**Windows PowerShell** (no activation script required)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r component1_streamlit_v4/requirements-pp2.txt
.\.venv\Scripts\python.exe -m pip check
$env:COMPONENT1_V5_PACKAGE = "$HOME\Research\V5\run-001"
$env:COMPONENT1_V5_TEST_PACKAGE = $env:COMPONENT1_V5_PACKAGE
.\.venv\Scripts\python.exe app.py --research --port 5001
```

Run from the repository root. Leave `FLASK_ENV` unset or set it to `development` in the shell. Leave `COMPONENT1_MODEL_PATH`, `COMPONENT1_CONTINUOUS_MODEL_PATH` and `COMPONENT1_METADATA_PATH` unset for the original V4 files. An explicit `--component1-package` overrides the V5 environment path. Git preserves LF for the verified feature source. Avoid line-ending conversions in editors.

1. Open the [dashboard](http://127.0.0.1:5001/dashboard) directly on loopback. Keep debug mode, port forwarding and proxies off. The [framework status](http://127.0.0.1:5001/api/framework/status) lists four independent components.
2. Check [Component 1 status](http://127.0.0.1:5001/api/component1/status) for `research_demo: true`, 44 features and prediction availability. Try the Medium sample in the [assessment](http://127.0.0.1:5001/component1/). Expect Medium Risk, score 2.766, signed SHAP values and three study suggestions.
3. For **V4 rollback**, stop with Ctrl+C and run `python app.py --research --component1-model v4 --port 5001`. In PowerShell use `.\.venv\Scripts\python.exe` in place of `python`. Verify 68 features. To restore V5, restart with `--research` and no model override. If port 5001 is busy, change the port in the command and links together.

#### What a fresh checkout provides

| Component | Team verification |
|---|---|
| 1 · Offloading | The private V5 package enables the protected research profile. Ordinary startup and WSGI keep the tracked V4 model. |
| 2 · Trust | The protocol and specification are available. The current shared version has no estimated SEM results. Offline R/lavaan analysis is separate. |
| 3 · Study patterns | With no local diary data the empty state is expected. The charts use Chart.js from `cdn.jsdelivr.net`. Check browser access before presenting. |
| 4 · Retention | Protocol, previews and simulation metrics are included. Without the optional model files the risk API uses a heuristic and the two recall prediction endpoints return HTTP 503. |

#### Verified team resources

For the group demonstration, obtain the trusted central Component 4 package and its **SHA-256 manifest digest through a separate trusted channel**. Pickles can execute code. Never trust a digest supplied only by an unverified download. Keep the package outside the checkout. It contains `team-resources.json` and these files.

```text
component4_trained_pipeline.pkl
brain_only_immediate_recall_model.pkl
genai_assisted_immediate_recall_model.pkl
brain_delayed_recall_model.pkl
genai_delayed_recall_model.pkl
```

After setting the V5 variables above, stop the server and use the following commands with your local paths. The digest file contains only the trusted 64-character digest.

```sh
export J26_TEST_RESOURCES="$HOME/Research/Central research resources"
export J26_RESEARCH_MANIFEST_SHA256="$(cat "$HOME/Research/Central research resources.sha256")"
python -m pytest -q tests/test_research_resources.py tests/test_central_research.py tests/test_component1_v5_demo.py
python app.py --research --research-resources "$J26_TEST_RESOURCES" --port 5001
```

```powershell
$env:J26_TEST_RESOURCES = "$HOME\Research\Central research resources"
$env:J26_RESEARCH_MANIFEST_SHA256 = (Get-Content -Raw "$HOME\Research\Central research resources.sha256").Trim()
.\.venv\Scripts\python.exe -m pytest -q tests/test_research_resources.py tests/test_central_research.py tests/test_component1_v5_demo.py
.\.venv\Scripts\python.exe app.py --research --research-resources "$env:J26_TEST_RESOURCES" --port 5001
```

Add `--component1-model v4` to the same startup command to retain the private package during rollback. Without `--research-resources`, the legacy local paths and preview behavior remain in effect. Use a clean checkout for the checks. The Windows V5 symlink rejection test needs directory symlink permission.

The [loader](app/research_resources.py) checks the private manifest and every file before deserialization. A mismatched model or changed central feature schema or metrics stops startup. The manifest has three fields.

| Field | Required content |
|---|---|
| `scope` | `J26-DS-310/local-research-v1` |
| `component4` | Map each filename in `MODELS` and `METADATA` to its SHA-256 digest. The six JSON files come from the central checkout. Retain the matching simulated model version. |
| `component3` | Use `null` until a consent-filtered, de-identified weekly export has documented approval. This disables implicit access to other local diary data. |

For an authorized weekly export only, the data steward supplies `component3_weekly_features.csv` with exactly the coded fields in `WEEKLY_COLUMNS` and optionally `other_prompt_purposes`. The steward supplies a new trusted manifest with `component3.sha256`, `component3.scope` set to `consented_deidentified_weekly_aggregates`, and a genuine `component3.approval_reference`. Integrity checks cannot establish consent. Keep raw surveys, identity keys and correspondence outside this package. The weekly file supports aggregate charts only. The central branch has no approved SEM result or longitudinal forecast package.

## Running the Application

### 1. Standard shared Flask app (V4)

With the same local dependencies, run `python app.py --port 5001` for V4 outside the research profile. Setting the package variable alone does not enable V5. For the local V5 demo use the [team commands above](#component-1-pp2-demo).

The separate `requirements.txt` supports general development, plotting and POSIX WSGI deployment. Historical Streamlit and training workflows have additional dependencies. They are unnecessary for the team demo.

### 2. Production WSGI Server (Gunicorn)
After the team approves production configuration, set `FLASK_ENV=production` and supply a securely managed `SECRET_KEY`. Run the dedicated WSGI entry point behind the approved reverse proxy, for example with `gunicorn --bind 127.0.0.1:8000 wsgi:app`.

### 3. Standalone Streamlit Research App (Component 1 Researcher Suite)
For internal model experimentation, comparative candidate model diagnostics, ROC curves, calibration plots, and SHAP beeswarm visualizations, a standalone Streamlit application is available:
```bash
streamlit run component1_streamlit_v4/integration/app_ui_v4.py
```
Open your browser at: **[http://localhost:8501](http://localhost:8501)**

> 📌 **Difference Between Flask and Streamlit:**
> - The **Flask application** started by `app:create_app` provides the shared navigation, component APIs, and student assessment.
> - The **Streamlit Application** (`component1_streamlit_v4/` on port 8501) is a specialized researcher testbed utilized during model development to compare all 7 Version 4 candidate estimators and inspect full diagnostic figures.

---

## Localhost Application Navigation URLs

| Page / View | URL | Purpose |
|---|---|---|
| **Home / Overview** | `http://127.0.0.1:5001/` | Research framework landing page and introduction |
| **Research Dashboard** | `http://127.0.0.1:5001/dashboard` | Main shared dashboard with component summaries and presentation mode |
| **Presentation Mode** | `http://127.0.0.1:5001/dashboard?presentation=1` | Widescreen projector view (sidebar collapsed, expanded charts) |
| **Framework Integration** | `http://127.0.0.1:5001/framework/` | Multi-component complementary evidence integration view |
| **Project** | `http://127.0.0.1:5001/project` | Research project background |
| **Component 1 (Active)** | `http://127.0.0.1:5001/component1/` | **AI-Assisted Learning Self-Reflection** assessment & prediction tool |
| **Component 2** | `http://127.0.0.1:5001/component2/` | Algorithmic Trust & Verification SEM construct explorer |
| **Component 3** | `http://127.0.0.1:5001/component3/` | Longitudinal study pattern analytics and weekly diary preview |
| **Component 4** | `http://127.0.0.1:5001/component4/` | Cognitive engagement and recall retention protocol explorer |

---

## Key API Endpoints

### Framework & Health
- `GET /health` — Lightweight application health check.
  - Response: `{"application": "Psychometric Learning Analytics Framework", "project_id": "J26-DS-310", "status": "ok"}`
- `GET /api/framework/status` — Reports analytical readiness of all four components.

### Component 1 (Cognitive Offloading)
- `GET /api/component1/status` reports the active service, version, feature count and readiness. The regular app uses V4 with 68 features. The local research profile uses V5 with 44 features unless explicitly rolled back to V4.
- `POST /api/component1/predict` — Executes model prediction and returns continuous score, risk tier, probabilities, and LinearSHAP attributions.
  - **Request Body:** JSON object containing `user_inputs` dictionary with Likert responses (1–5), GenAI tools, study frequency, and academic discipline.
  - **Sample Request:**
    ```json
    {
      "user_inputs": {
        "degree_field": "Computing_IT",
        "academic_year": 2,
        "age_group": 2,
        "ai_usage_freq": 2,
        "ai_time_per_week": 3,
        "tools_used": ["ChatGPT", "Google Gemini"],
        "Q20_task_delegation_freq": 3,
        "tasks_delegated": ["Explaining concepts"],
        "Q1_direct_use_freq": 3,
        "Q22_effort_on_ai_answers": 3,
        "Q2_verify_info": 3,
        "Q3_compare_sources": 3,
        "Q4_check_accuracy": 3,
        "Q5_understand_reasoning": 3,
        "Q6_modify_content": 3,
        "Q7_attempt_independently": 3,
        "Q8_complete_without_ai": 3,
        "Q9_learning_assistant": 3,
        "Q30_trust_accuracy": 3,
        "Q33_trust_appropriate_support": 3
      },
      "top_factors_count": 5
    }
    ```
  - **V4 response excerpt** from the sample request with the default artifacts. Only the leading factor is shown.
    ```json
    {
      "status": "success",
      "predicted_category": "Medium",
      "continuous_risk_score": 2.909,
      "confidence": 0.5223,
      "probabilities": {
        "low": 0.3328,
        "medium": 0.5223,
        "high": 0.1449
      },
      "model_architecture": "Thresholded Ridge Regressor (Ordinal)",
      "top_contributing_factors": [
        {
          "feature_name": "idx_passive_adoption",
          "human_label": "Passive Adoption (Direct Copying × Low Effort)",
          "linear_shap_contribution": 0.081,
          "effect": "increases predicted risk",
          "plain_explanation": "Directly copying outputs while investing little effort in review increases reliance.",
          "student_value": 9.0
        }
      ]
    }
    ```
  - Both services return HTTP 400 for an empty object. V5 requires all 20 answers and accepts an optional `top_factors_count` from 1 through 44.

### Components 2, 3, and 4
- `GET /api/component2/status` — Algorithmic trust SEM model readiness and status.
- `GET /api/component3/status` — Longitudinal dataset metrics and status.
- `GET /api/component3/summary` — Weekly study share, hours, and prompt distributions.
- `GET /api/component4/status` — Experimental retention evaluation stage and readiness.

---

## Automated Test Suite

The test suite covers shared application routes, security headers, Component 1 model isolation and rollback, probability validation, LinearSHAP and permutation SHAP, Component 3 longitudinal chart logic, and Component 4 retention analysis.

```bash
# The complete suite includes training fixtures. For inference only, use the PP2 checks above.
.venv/bin/python -m pytest tests/ -v

# Run targeted Component 1 adapter and V4 workflow tests
.venv/bin/python -m pytest tests/test_component1_adapter_integration.py tests/test_component1_ordinal_adapter.py tests/test_component1_v4_workflow.py -v

# Run Component 3 longitudinal tests
.venv/bin/python -m pytest tests/test_component3_longitudinal_charts.py -v

# Run Component 4 retention tests
.venv/bin/python -m pytest tests/test_component4_retention.py -v
```

The group branch passed **454 tests** on macOS ARM64 with Python 3.13.3 in a clean source snapshot using the private V5 and central Component 4 packages. Without `COMPONENT1_V5_TEST_PACKAGE` or `J26_TEST_RESOURCES`, their respective private checks skip. The resource tests used software examples for weekly data. All 33 desktop and mobile Chromium screenshots matched the pre-integration captures using the cached Chart.js asset. Native Windows execution remains unverified. Earlier offline and website V5 classifications agreed on 376/376 valid inputs at both five and 44 explanation factors. This measures software consistency. See [predictive accuracy](#v5-internal-research-results) separately.

---

## Research Ethics & Privacy

1. Keep Component 1 participant records, correspondence, authorization files, credentials, private model packages and generated research outputs outside Git. Review exact paths before staging.
2. **Academic Purpose Only:** Predictions are generated for exploratory self-reflection and academic research only. They do not constitute a psychological evaluation, cognitive diagnosis, or academic penalty.
3. **No Circular Data Leakage:** Section E target construct items (`Q10–Q15`) and Section G AI dependence items (`Q34–Q38`) are strictly excluded from predictors.

---

## Research Team & Branch Conventions

| Member | Student ID | Research Component | Git Branch |
|---|---|---|---|
| **Thisayuru E.L.H.** | **IT23426580** | **Component 1 — Cognitive Offloading Risk Prediction** | `it23426580` |
| Kumari A.M.W.P.G.S.R. | IT23217904 | Component 2 — Algorithmic Trust & SEM | `it23217904` |
| Dissanayake H.M.S.U. | IT23426344 | Component 3 — Longitudinal Study Analytics | `it23426344` |
| Sathsara G.L.H.G. | IT23155220 | Component 4 — Cognitive Retention Evaluation | `it23155220` |

### Permanent Development Rules
- **Never commit directly to `main`.** All work is committed to the component developer's student branch.
- Use Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
- Merges into `main` require code review and verified passing automated tests.

---

## Institution & License

- **Institution:** Sri Lanka Institute of Information Technology (SLIIT)
- **Centre:** Centre of Excellence in Artificial Intelligence (CoEAI) — Specialisation: Data Science
- **Research Project Code:** J26-DS-310
- **License:** Licensed for academic research purposes only. © 2024–2026 SLIIT Research Team.
