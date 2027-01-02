# Architecture – Psychometric Learning Analytics Framework

**Project ID:** J26-DS-310  
**Institution:** SLIIT – Centre of Excellence in Artificial Intelligence (CoEAI)  
**Status:** Prototype scaffold – research data collection in progress

---

## Overview

The Psychometric Learning Analytics Framework is composed of **four fully
independent analytical components**. Each component is self-contained in its
own service layer (`app/services/`) and route blueprint (`app/routes/`), and
produces its own set of analytical outputs.

The outputs of all four components are designed to be **integrated into a
single shared research analytics dashboard** once data collection and analysis
are complete.

---

## Component Independence

Each component operates independently in the following sense:

- It has its own data inputs (separate survey instruments, study diaries,
  experimental outputs).
- It applies its own analytical methodology (ML, SEM, time-series, NLP).
- It produces its own result artefacts (risk predictions, path coefficients,
  trend curves, NLP metrics).
- It is developed by an independent team member.

This independence ensures that delays or changes in one component do not
block the others.

---

## Four Analytical Components

| # | Component | Methodology | Team Member |
|---|-----------|-------------|-------------|
| 1 | Explainable Cognitive Offloading Risk Prediction | Calibrated Thresholded Ridge Regressor, LinearSHAP | IT23426580 |
| 2 | Algorithmic Trust & Verification Analysis | CFA, SEM, R/lavaan | IT23217904 |
| 3 | Longitudinal Study Pattern Analytics | Time-Series, Trend Analysis, Pandas | IT23426344 |
| 4 | GenAI-Assisted Cognitive Engagement & Retention | NLP, NLTK, spaCy, Statistical Analysis | IT23165220 |

---

## Application Architecture

The Flask application serves the web interface and component APIs. Each research
component has its own service layer; the framework layer reports readiness without
combining component results.

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart TD
    subgraph ClientLayer["Client Layer"]
        Browser["Web browser"]
    end
    subgraph PresentationLayer["Presentation Layer"]
        FlaskApp["Flask 3.1 application"]
        Templates["Jinja2 templates"]
        Assets["Static CSS and JavaScript"]
    end
    subgraph ServiceLayer["Application Services"]
        Routes["Blueprint routes"]
        C1Service["Cognitive offloading service"]
        C2Service["SEM status and results"]
        C3Service["Longitudinal analytics"]
        C4Service["Retention analysis"]
        FrameworkService["Framework readiness service"]
    end
    subgraph DataLayer["Data Layer"]
        C3Data[("Processed component 3 CSV")]
        LocalStorage[("Browser local storage")]
    end

    Browser -->|"HTTP requests"| FlaskApp
    FlaskApp -->|"registers"| Routes
    Routes -->|"renders pages"| Templates
    Templates -->|"page responses"| Browser
    Browser -->|"loads"| Assets
    Routes -->|"calls"| C1Service
    Routes -->|"calls"| C2Service
    Routes -->|"calls"| C3Service
    Routes -->|"calls"| C4Service
    Routes -->|"reads readiness"| FrameworkService
    C3Service -->|"reads analysis data"| C3Data
    Browser -->|"stores validated drafts"| LocalStorage
```

### Technology Stack Summary

| Layer | Technology | Version | Purpose |
|-------|------------|---------|---------|
| Runtime | Python | >= 3.10 (tested on 3.13) | Runs the Flask application and services |
| Machine Learning | scikit-learn | 1.7.1 | Version 4 Ridge regression pipeline and preprocessing |
| Model Serialization | joblib | >= 1.4.0 | Serialized model loading |
| Numerical & Data | NumPy, Pandas, SciPy | numpy>=2.0, pandas>=2.2, scipy>=1.13 | Numerical operations, tabular manipulation, CDF calculations |
| Web framework | Flask | 3.1.0 | Application factory, routes, and JSON APIs |
| Production WSGI | Gunicorn | >= 22.0.0 | Production HTTP WSGI server |
| Templates | Jinja2 | Flask dependency | Renders server-side HTML pages |
| Spreadsheet input | openpyxl | >= 3.1.5 | Reads weekly Excel input files |
| Front end | HTML5, CSS3, Vanilla JavaScript | Web standards | Displays pages and provides browser interactions |

### Data Storage & External Services

The application has no database, cache, or external API integration. Component 3
reads its processed CSV dataset from the local `data/processed/` directory, while
validated Component 3 drafts are kept in browser local storage. R/lavaan analysis
for Component 2 is performed outside the Flask runtime; only validated outputs
are intended for later display.

### Key Architectural Decisions

- The four analytical components have separate routes and service packages.
- The framework status service imports component services directly and reports
  readiness only; it does not create a combined score or model.
- Research submissions are not persisted by the validation APIs.

### Component Relationships

This diagram summarizes the main runtime calls between browser pages, route
blueprints, component services, and the framework readiness service.

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart LR
    subgraph ComponentPresentation["Presentation"]
        CBrowser["Web browser"]
        CTemplates["Jinja2 component pages"]
        CAssets["Component JavaScript"]
    end
    subgraph ComponentRoutes["Route Blueprints"]
        CUiRoutes["Page routes"]
        CApiRoutes["JSON API routes"]
    end
    subgraph ComponentServices["Business Logic"]
        CCognitive["Cognitive offloading"]
        CSem["SEM status and results"]
        CLongitudinal["Longitudinal analytics"]
        CRetention["Retention analysis"]
        CFramework["Framework status and registry"]
    end
    subgraph ComponentData["Data"]
        CProcessed[("Component 3 processed CSV")]
        CLocal[("Browser local storage")]
    end

    CBrowser -->|"requests pages"| CUiRoutes
    CUiRoutes -->|"renders"| CTemplates
    CTemplates -->|"returns HTML"| CBrowser
    CBrowser -->|"calls JSON APIs"| CApiRoutes
    CBrowser -->|"uses"| CAssets
    CApiRoutes -->|"validates or queries"| CCognitive
    CApiRoutes -->|"reads metadata"| CSem
    CApiRoutes -->|"queries"| CLongitudinal
    CApiRoutes -->|"validates or queries"| CRetention
    CApiRoutes -->|"requests readiness"| CFramework
    CFramework -->|"reads status"| CCognitive
    CFramework -->|"reads status"| CSem
    CFramework -->|"reads status"| CLongitudinal
    CFramework -->|"reads status"| CRetention
    CLongitudinal -->|"loads data"| CProcessed
    CAssets -->|"keeps validated drafts"| CLocal
```

### Component Inventory

| Component | Layer | Type | Responsibility |
|-----------|-------|------|----------------|
| Flask blueprint routes | Presentation | Web and API routes | Render pages and expose component endpoints |
| Cognitive offloading service | Business logic | Model service | Version 4 inference service (Component1IntegrationServiceV4 / CognitiveOffloadingModelService); executes calibrated 3-class risk predictions with closed-form LinearSHAP feature attributions |
| SEM analysis service | Business logic | Status and result services | Reports analysis status and gates access to empirical results |
| Longitudinal analytics service | Business logic | Analysis service | Reads processed weekly data and provides analysis summaries |
| Retention analysis service | Business logic | Analysis service | Reports readiness and gates access to experimental results |
| Framework status service | Integration | Readiness service | Reads component readiness without aggregating analytical results |
| Component 3 processed CSV | Data | Local file | Supplies data to longitudinal analysis |
| Browser local storage | Data | Client-side storage | Keeps validated Component 3 drafts in the browser |

---

## Data Flow (planned)

```
[Data Collection]
    ↓
[data/raw/]  (never committed to git)
    ↓
[Preprocessing – notebooks/ or services/]
    ↓
[data/processed/]  (never committed to git)
    ↓
[Component 1–4 Service Layers]
    ↓
[Dashboard – /dashboard]
```

---

## Component 1 Architecture – Cognitive Offloading Risk Prediction

### Model selection and isolation

The [central Flask entry point](../app.py) and WSGI application default to the V4 triplet. With `--research` the same application defaults to V5 and requires its verified package. The override `--research --component1-model v4` retains the same local protections during rollback. The [factory selection service](../app/services/cognitive_offloading/selection.py) scopes that choice to the app instance. Assessment routes and the framework status API use the same service. In the research profile the app disables debugging and rejects proxies, remote clients and cross-origin submissions. Restarting without the two selection arguments restores V4 without rewriting artifacts.

The [V5 adapter](../app/services/cognitive_offloading/v5_adapter.py) checks the pinned manifest, feature implementation and model bytes before deserialization. The [browser transform](../component1_streamlit_v4/scripts/anonymous_v5/features.py) maps exactly 20 answers to 44 ordered features. The saved median imputer, standardizer and Ridge regressor (α = 64) produce a raw score. Both the three-class rule and Gaussian residual probabilities use this unrounded score. Only the display is bounded to 1–5. The SHAP baseline plus shown and remaining signed contributions equals the raw score in score points.

The [internal estimates](../README.md#v5-internal-research-results) distinguish 57.18% accuracy for the tuned Ridge family from 53.99% for the nested selection procedure. The demo reuses the frozen refit with no independent validation claim. See [startup and rollback](../README.md#component-1-pp2-demo).

The [anonymous training runner](../component1_streamlit_v4/scripts/anonymous_v5/__main__.py) is separate from Flask inference. Its private research root supplies the Phase 2.1 intake tools, Phase 7 profile and modules, hierarchy code, earlier optimization and explanation dependencies, approved derivatives and separately verified permissions. Reproducing the optional model comparisons also requires their matching offline libraries and, for TabPFN, the verified local weights. These private dependencies are outside the PP2 demo installation.

### V7 internal evaluation

The [offline runner](../component1_streamlit_v4/scripts/anonymous_v7/) revalidates the approved V5 intake and compares it with the bound V6 archive before fitting. The study uses the original 376 anonymous browser-compatible submissions. Groups protect known links, but the survey cannot establish unique participants. The earlier collection concern affects 298 retained rows. Reuse across versions makes this an exploratory internal comparison.

The mean of Q10–Q15 defines Low (≤2.667), Medium (>2.667 to 3.500) and High (>3.500). These six ratings are training outcomes only. The 20 browser answers yield 32 nonredundant main predictors. Within each training partition an optional elastic net screens up to six additional terms representing autonomy, dependence, delegation breadth, trust and verification interactions. All scaling and supervised projections use training rows only.

- **Graded items** estimate 24 cumulative events with partially pooled item slopes and combine the six response distributions under varying dependence.
- **Latent scores** use partial least squares on the cumulative events, followed by a regularized predictive Student-t distribution conditional on the projection.
- **Local experts** shrink conditional slopes towards a shared model. A soft gate uses dependence versus autonomy or trust versus verification.
- **Probability blending** learns nonnegative weights summing to one with a penalty towards equal weights.

Each of the five fixed outer folds contains a separate five-fold grouped search. Two initial configurations per family precede Gaussian-process expected improvement, with a maximum of seven trials and early stopping after three stalled trials once four have run. Calibration, blend weights and the decision rule use inner out-of-fold predictions. Rules include thresholding the score, maximizing class probability and minimizing ordinal cost. The latter two can differ from thresholding a predicted mean. Reference labels never change. Only the outer predictions estimate performance.

#### Matched results

All rows cover 376/376 assessments. Family rows are exploratory comparisons. Selection rows evaluate the complete inner choice among candidates. AUC is macro one-vs-rest. Lower multiclass Brier scores are better.

| Method | Accuracy | Macro precision | Macro recall | Macro F1 | Recall Low / Medium / High | AUC | Brier |
|---|---:|---:|---:|---:|---|---:|---:|
| V5 Ridge 44 | 57.18% | 62.30% | 56.92% | 57.55% | 50.37% / 69.47% / 50.91% | 0.7472 | 0.5404 |
| V5 selection | 53.99% | 54.54% | 54.14% | 54.28% | 56.30% / 48.85% / 57.27% | 0.7191 | 0.5665 |
| V6 behavioural elastic net | 56.38% | 61.91% | 56.11% | 56.84% | 49.63% / 68.70% / 50.00% | 0.7479 | 0.5388 |
| V6 selection | 54.26% | 54.84% | 54.30% | 54.52% | 60.74% / 45.80% / 56.36% | 0.7406 | 0.5482 |
| V7 graded items | 56.38% | 60.65% | 55.76% | 56.46% | 55.56% / 67.18% / 44.55% | 0.7485 | 0.5440 |
| V7 latent scores | 52.39% | 54.64% | 52.39% | 53.06% | 54.81% / 49.62% / 52.73% | 0.7357 | 0.5505 |
| V7 local experts | 54.52% | 58.79% | 54.48% | 55.15% | 48.89% / 61.83% / 52.73% | 0.7426 | 0.5472 |
| V7 probability blend | 56.38% | 60.14% | 55.99% | 56.84% | 56.30% / 62.60% / 49.09% | 0.7448 | 0.5443 |
| V7 selection | 52.13% | 54.74% | 52.04% | 52.83% | 54.81% / 50.38% / 50.91% | 0.7374 | 0.5506 |

V7 selected the blend in two folds and the latent model in three. V7 selection accuracy was 52.13% (95% interval 47.07–56.91%) and macro F1 was 52.83% (47.91–57.55%). The paired macro F1 difference against V5 Ridge was −4.72 percentage points (−8.31 to −1.21) and against V6 selection was −1.69 points (−5.96 to +2.50). These 5,000 paired bootstrap samples resample submission groups within fixed folds. They condition on the observed predictions and omit refitting and repeated-study uncertainty.

Confusion matrices use reference rows and predicted columns in Low, Medium, High order.

| Model | Actual Low | Actual Medium | Actual High |
|---|---|---|---|
| V5 Ridge 44 | 68, 59, 8 | 17, 91, 23 | 3, 51, 56 |
| V6 selection | 82, 43, 10 | 34, 60, 37 | 10, 38, 62 |
| V7 probability blend | 76, 52, 7 | 23, 82, 26 | 3, 53, 54 |
| V7 selection | 74, 53, 8 | 29, 66, 36 | 4, 50, 56 |

The V6 replacement rule required a gain of at least two macro F1 points, a positive lower paired bound, no accuracy loss and no class recall loss over five points. V7 failed all four checks. V5 Ridge remains the local research choice. There is no V7 deployment artifact.

#### Interpretation and limits

The six-item outcome had internal consistency α = 0.865. The [item probes](../component1_streamlit_v4/scripts/anonymous_v7/diagnostics.py) reduced squared error by only 15–28% relative to predicting each training mean. Interaction terms raised score MAE from 0.501 to 0.506. Only 41–45% of the 15 closest training neighbours in the 49-feature view shared the held submission’s class on average across the three classes. V5 accuracy differed by AI usage frequency (64.10% for levels 1–2, 52.27% for levels 3–4). These findings indicate overlap and possible distribution shift. They do not establish a mathematical ceiling.

V7 permutation SHAP explains calibrated High Risk probability in percentage points. Each of the 20 answers moves as a unit and all transformations are recomputed. On 40 held examples with training-only backgrounds, mean absolute contributions were greatest for delegation frequency (6.78), AI usage frequency (5.48) and direct adoption (4.78). Maximum additivity error was below 3 × 10⁻¹⁴ points. Mean rank correlation across repeated explanations was 0.974. The central V5 interface retains exact Linear SHAP in continuous score points. Neither method identifies causal effects.

The 90% objectives remain unmet. With about 300 training rows per outer fold, modest learning-curve gains and previous foundation-model comparisons, this study prioritized new item and conditional mechanisms over larger neural models. It did not extend the approved browser inputs to full-survey teachers. A material information gain would require evidence for a more informative independent measurement or more reliable reference, followed by a prospective evaluation. The study changed neither the instrument nor the labels.

#### Reproduction in the approved private workspace

Use the same offline environment and trusted research source directories as V5. The custodian supplies the original training authorization digest in `V5_AUTH_SHA256` and the separately verified V6 inventory digest in `V6_INVENTORY_SHA256`. The V6 inventory binds the aligned input and held predictions. Never calculate a trusted digest from an untrusted package.

```bash
.venv/bin/python -B -m component1_streamlit_v4.scripts.anonymous_v7 \
  --research-root "$RESEARCH_ROOT" --output "$PRIVATE_RUN" \
  --v6-inventory-sha256 "$V6_INVENTORY_SHA256"
```

The output must be a new private directory outside Git or the corresponding checkpoint directory. The same command resumes completed folds when the protocol and source hashes match. The original run preserves byte-exact source copies alongside its private checkpoints. The committed modules differ only in terminal blank lines. To resume the archived study with its pinned source, use the command below from the repository root with the same trusted environment. Detailed checkpoints include individual outputs and must remain private.

```bash
PYTHONPATH=. .venv/bin/python -B "$PRIVATE_RUN/resume.py" \
  --research-root "$RESEARCH_ROOT" --v6-inventory-sha256 "$V6_INVENTORY_SHA256"
```

### V8 predictive feasibility

The [V8 runner](../component1_streamlit_v4/scripts/anonymous_v8/) validates the existing approvals, pairs the full survey with the 376 browser-compatible submissions and uses the same five outer and five inner grouped folds. All valid assessments received predictions. No held label was used for fitting, calibration or selection. This cohort informed earlier development, so the estimates are exploratory and internal.

For a conservative comparison, both arms omit Q5, Q8 and Q9, which could mirror the outcome, and their derived features. The wider arm also omits the dependence warning Q19. The matched browser subset has 29 predictors from 17 of the 20 answers. It differs from the unchanged 44-feature V5 model using all 20 answers. The teacher adds 17 attitude items and nine purpose and checkbox breadth variables to the same subset. The extra variables are contemporaneous survey responses, unavailable to the student at inference. Q10–Q15 remain the reference only.

| Fixed Ridge comparison (α = 64) | Accuracy | Macro precision | Macro recall | Macro F1 | Score RMSE |
|---|---:|---:|---:|---:|---:|
| Matched browser subset | 53.72% | 60.26% | 53.21% | 53.78% | 0.6426 |
| Subset + attitudes | 55.32% | 61.25% | 54.98% | 55.43% | 0.6650 |
| Subset + purposes and breadth | 50.80% | 56.36% | 50.38% | 51.00% | 0.6496 |
| Full-survey teacher after screening | 54.52% | 59.65% | 54.12% | 54.42% | 0.6742 |
| Browser-only student | 52.93% | 60.19% | 52.43% | 52.82% | 0.6417 |
| Training-selected rule | 53.72% | 60.26% | 53.21% | 53.78% | 0.6426 |

Training used fold-specific standardization and a Gaussian residual spread from inner held predictions. The student learned from 65% observed score and 35% cross-fitted teacher score. Every inner fit regenerated soft labels from three grouped splits of its own training rows. The conditional rule required at least a 1% inner RMSE reduction by both teacher and student relative to the matched browser subset. It retained the direct browser model in all five folds.

The teacher corrected 28 classifications and lost 25. Its accuracy difference was +0.80 percentage points (paired 95% interval −2.93 to +4.53), with higher score error. The student gained two and lost five (−0.80 points, −2.13 to +0.53). The intervals use 5,000 submission-group resamples within fixed folds. In a separate descriptive check, the held teacher-minus-browser score increment correlated weakly with observed minus predicted V5 scores after within-fold centering (r = −0.048, 95% interval −0.151 to +0.054). These comparisons do not isolate the exact value of every omitted survey answer.

**Limits of prediction.** Mean outcome rose from 2.26 to 3.70 across fifths of the frozen V5 held predictions. Within those bands, 62.04% of outcome variance remained (95% interval 53.72–69.28%). This includes variation hidden by grouping and shared item variation. It cannot be interpreted as purely random measurement error. Despite six-item internal consistency of 0.865, test–retest stability is unknown. Of 161 errors, 97 occurred more than one-sixth of a predicted score point from either cutoff. Even fixing every nearer error would leave only 279/376 correct. Reaching 90% requires 339/376, a net gain of 124 over V5.

The strongest observed family remains V5 Ridge at 57.18% accuracy (conditional 95% interval 52.66–62.23%). This is an empirical reference, not an upper bound. Additional independent, performance-based evidence such as success on an unaided task or rejection of incorrect AI advice could test whether more signal exists. Repeated measurement could assess the reference stability. Any such change needs research approval and prospective validation. This comparison changed no questionnaire, thresholds, eligible rows or website inputs.

To reproduce or resume, use the V7 environment and original trusted digests with a **different private output directory**. The existing manifest binds both original derivatives. The runner rejects a changed protocol, unauthorized inputs and mismatched groups.

```bash
.venv/bin/python -B -m component1_streamlit_v4.scripts.anonymous_v8 \
  --research-root "$RESEARCH_ROOT" --output "$PRIVATE_V8_RUN" \
  --v6-inventory-sha256 "$V6_INVENTORY_SHA256"
```

### V9 reference measurement

The [offline measurement runner](../component1_streamlit_v4/scripts/anonymous_v9/) uses the authorized 376 submissions and archived held predictions. Every comparison retains the mean of Q10–Q15, thresholds 2.667 and 3.500, and all three classes. No new predictor was fitted. V5 Ridge correctly classified 215/376 submissions (57.18%) with 100% coverage. The full V5 selection procedure reached 53.99%. Both estimates are internal and the cohort has informed multiple comparisons.

#### Item consistency and dimensionality

Raw Cronbach’s α was 0.865 (bootstrap 95% interval 0.842–0.884). Pearson inter-item correlations ranged from 0.461 to 0.581. Each corrected correlation below compares an item with the sum of the other five. The deletion column is a sensitivity statistic only. All six items were kept.

| Reference item | Corrected r | Rank correlation | Ordinal loading | α if omitted |
|---|---:|---:|---:|---:|
| Q10 Memory reliance | 0.676 | 0.685 | 0.763 | 0.839 |
| Q11 Avoiding mental effort | 0.647 | 0.660 | 0.731 | 0.844 |
| Q12 Accepting without understanding | 0.688 | 0.680 | 0.787 | 0.837 |
| Q13 Reduced problem-solving | 0.647 | 0.632 | 0.742 | 0.844 |
| Q14 Dependence on AI | 0.640 | 0.627 | 0.730 | 0.846 |
| Q15 Reduced independent thinking | 0.660 | 0.650 | 0.742 | 0.842 |

Two-stage polychoric correlations ranged from 0.502 to 0.628. Standardized α on that latent correlation matrix was 0.885. [Ordinal parallel analysis](https://pubmed.ncbi.nlm.nih.gov/23046000/) compared each eigenvalue with its 95th percentile across 999 independent within-item permutations. The first two roots were 3.805 and 0.556 against 1.269 and 1.152. One dominant dimension was supported. The unweighted one-factor fit had an off-diagonal residual RMS of 0.028. This does not establish strict unidimensionality or invariance between collections.

#### Uncertainty around the reference

Using raw α as an approximate reliability coefficient gives a classical standard error of measurement of 0.300 score points (3,000 submission resamples, 95% interval 0.289–0.311). [Internal consistency has limited scope](https://pmc.ncbi.nlm.nih.gov/articles/PMC4816140/). We have no observed retest. Totals 16, 17, 21 or 22 lie one item point from another class. These 94 submissions accounted for 49 of 161 errors. Correcting every one of those 49 would still leave 112 errors and only 70.21% accuracy. Reaching 90% requires 124 net additional correct classifications.

A sensitivity calculation integrates the original score distribution under a normally distributed common trait, fixed item thresholds and conditionally independent responses. It assumes the same trait on two parallel forms. Model-implied class agreement was 71.34% overall and 61.65% for an initial Medium classification. An observer who knew the trait exactly and chose its modal class would match 79.23% of ratings under these assumptions. These numbers are hypothetical. They measure neither observed stability nor a predictive ceiling. The model underestimated the frequency of six identical ratings (2.36% implied versus 5.85% observed).

#### Alignment and collection sensitivity

Five content hypotheses linked review effort to avoidance, understanding to acceptance, independent attempts to problem-solving, delegation to dependence, and assistant use to reduced thinking. The mean direction-aligned Spearman correlation was 0.119 for matched pairs versus 0.109 for each predictor’s other five items. The difference was 0.010 (2,000 submission resamples, 95% interval −0.023 to +0.044). Q20 delegation correlated 0.333 with Q14 dependence and 0.343 on average with the other items. No website question directly measures the memory reliance in Q10.

| Scope | n | Raw α | One-factor residual RMS | V5 accuracy under pooled training |
|---|---:|---:|---:|---:|
| Earlier submissions | 72 | 0.828 | 0.077 | 51.39% |
| Collection pattern under review | 298 | 0.862 | 0.032 | 58.72% |
| All outside that pattern, including six later submissions | 78 | 0.816 | 0.081 | 51.28% |

The last row overlaps the first. The six later submissions are too few for separate inference. Sparse response levels make the smaller factor fits less precise. Adjacent reference ratings matched 57.5% of the time in the earlier group and 37.9% in the 298. Different case mix or response habits can produce such differences. No response was invalidated. After centering within each collection, the largest absolute correlation between three website response styles and three V5 error measures was 0.105. All nine simultaneous bootstrap bands included zero.

#### Decision and minimum next evidence

The approved inputs provided no compelling new signal for another predictive model. Component 2 has no verified individual score linked to this cohort. Component 3 diary codes and Component 4 task references have no authorized crosswalk to these anonymous submissions. Later recall would also be unavailable when predictions are made. The separate behavioural instruments have no matched authorized observations here. No cross-component data were joined.

A prospective study could first repeat the unchanged six-item scale under stable conditions to estimate category agreement. A short independently scored task before prediction could measure unaided recall or detection of incorrect AI advice. Predefine consent, a study-specific linkage key, timing and a frozen V5 comparator. Evaluate added value on independent participants with all valid assessments counted, class-specific uncertainty and the original cutoffs. None of these changes has been implemented or guarantees 90%.

The same trusted authorization environment as V8 is required. Use a dedicated private output path. Repeating the command verifies existing checkpoints before reuse.

```bash
.venv/bin/python -B -m component1_streamlit_v4.scripts.anonymous_v9 \
  --research-root "$RESEARCH_ROOT" --output "$PRIVATE_V9_RUN" \
  --v6-inventory-sha256 "$V6_INVENTORY_SHA256"
```

### Component 1 predictive audit

**Decision.** Keep the V5 research model and V4 rollback. The 57.18% historical accuracy describes the 44-feature Ridge family selected after comparing results. Its five training partitions used α of 64, 12, 64, 64 and 64. The packaged full-data refit uses 64. The complete inner model selection procedure achieved 53.99%. The repeated use of this cohort limits both estimates to exploratory internal evidence.

**Inputs and outcome.** The approved intake verified the source mapping, consent, exclusions, anonymous grouping and derivatives. Four of 380 retained submissions lacked a representable browser selection. All 376 valid browser assessments were included, with no missing predictor values. An independent reconstruction from the full projection matched the ordered 44 features, including one of five faculties, ordinal codes, checkbox indicators, counts and composites. Extra survey-only options affected 37 tool counts and 21 task counts across 49 rows. The browser counts only visible selections. Q10–Q15 enter only their unweighted mean. Low includes 2.667 and Medium includes 3.500.

The centered 41, 44 and 49 columns have ranks 34, 34 and 39. Adding three normalized means changes Ridge regularization without adding independent observations. Correlated columns can share SHAP credit. Numerical agreement cannot establish equivalent interpretation. For example, Forms Q30 and Q33 ask about accuracy and appropriate support. Website items 19 and 20 add trust without verification and preference over personal reasoning. This limits transfer to the website but cannot explain errors within the Forms sample.

**Validation correction.** In the archived scikit-learn 1.7.1 splitter, shuffled class counts could become detached from group indices. The original five held folds had 19, 23, 20, 18 and 30 High cases. No submission group crossed folds. For new runs, unique submission groups use seeded stratified folds. Repeated groups receive shuffled codes before unshuffled grouped stratification. Every partition used by the optional blend must support its own grouped splits. Historical analysis explicitly replays the archived schedule. Use the original source revision for historical source-bound checkpoints.

**Why one additional test.** V5 predicted 201 Medium cases against 131 observed. The held score SD was 0.547 versus 0.817 observed, and 150 of 161 errors were adjacent. Only three residuals exceeded 2.5 scaled median absolute deviations from the median, accounting for 7.35% of squared error. These findings favored testing both boundaries over downweighting outliers. V6–V8 already tested interactions, conditional spread, latent scores, blending and extra survey predictors. V9 found limited item-specific alignment.

**Paired sensitivity study.** Each new held fold had 22 High cases. Across identical five outer and five inner folds, both arms standardized the same 44 columns on training rows. Both compared α of 64, 12 and 150 by inner mean macro F1, High recall and lower RMSE, in that order. Gaussian probability spreads came from inner held residuals. The challenger added 32 training-only Nyström RBF terms and squared hinge penalties around both fixed cutoffs to Ridge score loss. Its margin was half the distance between cutoffs. This tests the combined change. The different folds and search budget preclude attributing the change from historical V5 to stratification alone.

| New schedule, 376/376 covered | Accuracy | Macro precision | Macro recall | Macro F1 | Recall Low / Medium / High | AUC | Brier |
|---|---:|---:|---:|---:|---|---:|---:|
| Ridge | 56.65% | 60.91% | 56.56% | 57.15% | 49.63% / 66.41% / 53.64% | 0.7581 | 0.5347 |
| Kernel ordinal margin | 52.93% | 59.11% | 52.28% | 52.95% | 48.89% / 67.94% / 40.00% | 0.7458 | 0.5454 |

The challenger rescued 11 predictions and lost 25. Accuracy changed by −3.72 percentage points (95% interval −6.91 to −0.80) and macro F1 by −4.20 points (−7.43 to −1.15). The Medium recall difference of +1.53 points was inconclusive (−3.70 to +6.56). Intervals use 5,000 paired group resamples within fixed folds and exclude refitting uncertainty. All four replacement checks failed. No replacement was packaged.

**Calibration and Flask.** For 40 historical held predictions the threshold class differed from the probability mode. Eight-bin expected calibration error was 0.0356 for assigned-class confidence and 0.0494 for modal confidence. Future evaluations report both. The website already uses assigned-class confidence. The pinned V5 refit matched the central Flask API on 376 decisions and 16,544 named linear SHAP values. Maximum raw score reconstruction error was below 10⁻¹⁵. This validates implementation only. Contributions explain the unrounded score relative to the training mean and do not imply causal effects.

**Reproduction.** Use the private V9 authorization environment, pinned V5 package and a new owner-only output folder outside Git. The recorded experiment used commit `81ef464`. The current launcher rechecks Flask on each resume. It rejects changed protocol hashes. The five fold checkpoints include private predictions.

```bash
.venv/bin/python -B -m component1_streamlit_v4.scripts.predictive_audit \
  --research-root "$RESEARCH_ROOT" --output "$PRIVATE_AUDIT_RUN" \
  --v6-inventory-sha256 "$V6_INVENTORY_SHA256"
```

### Default V4 pathway

#### Target Construction vs. Predictor Preparation Separation

To uphold research integrity and eliminate **data leakage**, the pipeline strictly separates:

```
[Survey Administration]
      │
      ├─────────────────────────────────────────────┐
      ▼                                             ▼
Target Construction Items                     Predictor Items (68 features)
(validated cognitive offloading scale items)  (GenAI frequency, reliance, verification, study habits)
      │                                             │
      ▼                                             ▼
Continuous Target Scale [1.0, 5.0]             Feature Alignment & Transformation
      │                                             │
      └─────────────────────┬───────────────────────┘
                            ▼
                 80/20 Stratified Split
                            ▼
             Repeated Stratified 5-Fold CV
                            ▼
                     Model Selection
       (Ridge Regressor vs RF, XGBoost, Ordinal)
                            ▼
           Champion Model: Calibrated Thresholded
                   Ridge Regressor (V4)
                            ▼
            Threshold Decision Logic & Probability
        Low: [1.0, 2.667] | Med: (2.667, 3.500] | High: (3.500, 5.0]
                            ▼
              LinearSHAP Feature Attribution
               phi_j = beta_j * (x_j - x_bar_j)
                            ▼
           Integrated Flask UI & Standalone Streamlit
```

> **Target Leakage Rule:** Cognitive-offloading scale items used to construct the
> continuous and ordinal risk targets are **strictly excluded** from the 68 predictor features.

### Champion Model Specification & Mathematical Derivation

- **Architecture:** Calibrated Thresholded Ridge Regressor with exact closed-form LinearSHAP attributions.
- **Artifacts:**
  - `models/thresholded_ridge_v4.joblib`: Serialized Ridge estimator with cutoff and calibration parameters.
  - `models/continuous_regressor_v4.joblib`: Serialized continuous Ridge regressor.
  - `models/pipeline_metadata_v4.json`: Comprehensive configuration, feature names, baseline means, thresholds, and cross-validation performance metrics.
- **Inference Pipeline:**
  1. **Input Alignment:** Receives questionnaire responses (dict), aligns against the 68 expected training columns, and imputes missing optional items using precomputed training medians.
  2. **Continuous Prediction:** Computes continuous score $\hat{y} = \mathbf{x}^T \boldsymbol{\beta} + \beta_0$, clamped to $[1.0, 5.0]$.
  3. **Ordinal Categorisation:**
     $$\text{Risk Level} = \begin{cases} \text{Low Risk} & \text{if } \hat{y} \le 2.667 \\ \text{Medium Risk} & \text{if } 2.667 < \hat{y} \le 3.500 \\ \text{High Risk} & \text{if } \hat{y} > 3.500 \end{cases}$$
  4. **Calibrated Probabilities:** Calibrated 3-class distribution ($P_{\text{low}}, P_{\text{med}}, P_{\text{high}}$) computed via standardized Gaussian CDF distance margins around V4 decision thresholds ($t_1=2.667, t_2=3.500$).
  5. **Explainability (LinearSHAP):** Exact closed-form Shapley values computed as:
     $$\phi_j = \beta_j \cdot (x_j - \bar{x}_j)$$
     Identifies top risk-increasing and risk-mitigating behavioural contributors without sampling approximations.

### Service Layer Design

- `schemas.py`: Input category enumerations, allowed ranges, and anonymous participant reference validation.
- `validation.py`: Schema validation, sanitisation, and constraint checking.
- `integration_service.py`: `Component1IntegrationServiceV4` production inference engine encapsulating model loading, feature alignment, prediction, confidence estimation, and LinearSHAP calculation.
- `model_service.py`: `CognitiveOffloadingModelService` singleton bridging Flask routes with `Component1IntegrationServiceV4`.
- `routes/component1.py`:
  - `GET /component1/`: Interactive assessment UI rendering dynamic survey controls and prediction cards.
  - `GET /api/component1/status`: Reports readiness, the active artifact version (`v4_performance_experiments` for V4), model architecture, and feature count.
  - `POST /api/component1/predict`: Live inference endpoint returning risk class, continuous score, calibrated probabilities, and top SHAP attributions.
  - `POST /api/component1/validate-input`: Pre-prediction schema validation endpoint.
- `component1_streamlit_v4/`: Standalone Streamlit application providing interactive parameter exploration and real-time risk simulation.

---

## Component 2 Architecture – Algorithmic Trust & Verification Analysis

### Latent Constructs

Component 2 investigates five theoretical constructs operationalised via psychometric survey scales:

| Code | Construct Name | Role in Structural Model |
|------|----------------|--------------------------|
| **AT** | Algorithmic Trust | Antecedent Construct |
| **PU** | Perceived Usefulness | Antecedent Construct |
| **VB** | Verification Behaviour | Behavioural Mechanism (Mediator) |
| **AD** | AI Dependence | Learning / Reliance Outcome |
| **LC** | Learning Confidence | Learning / Reliance Outcome |

### Methodological Stages

1. **Measurement Model Stage (Confirmatory Factor Analysis):**
   - Evaluates indicator factor loadings ($\lambda \ge 0.70$).
   - Tests construct reliability using Composite Reliability ($\text{CR} \ge 0.70$) and Cronbach's $\alpha \ge 0.70$.
   - Assesses convergent validity via Average Variance Extracted ($\text{AVE} \ge 0.50$).
   - Evaluates discriminant validity using the Fornell-Larcker criterion and Heterotrait-Monotrait ratio ($\text{HTMT} < 0.85 / 0.90$).

2. **Structural Model Stage (Structural Equation Modelling):**
   - Assesses hypothesised direct pathways from antecedents to outcomes.
   - Evaluates overall goodness of fit using $\chi^2/\text{df}$, CFI, TLI, RMSEA, and SRMR.

3. **Mediation Analysis Stage:**
   - Evaluates whether Verification Behaviour serves as an indirect behavioural mechanism linking Algorithmic Trust to AI Dependence and Learning Confidence.
   - Applies non-parametric bootstrapping (5,000 resamples) with 95% bias-corrected confidence intervals.

### Analytical and Architectural Boundary: R/lavaan vs. Flask

A strict separation of concerns is maintained between statistical estimation and web visualization:

```
┌────────────────────────────────────────────────────────┐
│            R / lavaan Research Environment             │
│  - Survey data screening & psychometric cleaning       │
│  - CFA measurement model estimation (MLR estimator)     │
│  - Structural Equation Model path estimation           │
│  - Bootstrapped mediation analysis (5,000 resamples)   │
│  - Parameter estimate & fit index export               │
└───────────────────────────┬────────────────────────────┘
                            │ Validated JSON / CSV export
                            ▼
┌────────────────────────────────────────────────────────┐
│            Flask Web Application Backend               │
│  - `app/services/sem_analysis/schemas.py`: metadata   │
│  - `app/services/sem_analysis/status_service.py`       │
│  - `app/services/sem_analysis/result_service.py`       │
│    (SemResultService raises error if unvalidated)     │
│  - `GET /api/component2/status`                        │
│  - `GET /api/component2/specification`                 │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│          Dashboard Presentation Layer (/component2/)   │
│  - Interactive construct exploration                   │
│  - Planned model specification visualisations          │
│  - Results display only after empirical validation     │
└────────────────────────────────────────────────────────┘
```

> **Architectural Boundary Rule:** All statistical SEM calculations (factor extraction, covariance estimation, fit indices, bootstrap resampling) remain strictly governed within the **R / lavaan** psychometric research environment. The Flask application does **not** estimate SEM or simulate statistics in real-time; it serves exclusively as an analytics consumer and presentation layer for validated empirical outputs.

---

## Component 3 Architecture – Longitudinal Study Pattern Analytics

### Weekly Participant Record Structure

Component 3 tracks study behaviour and academic prompt interactions across repeated weekly observations (4–6 weeks planned duration):

| Variable | Type / Constraints | Description |
|----------|-------------------|-------------|
| `participant_reference` | String (1–20 chars, regex `^[A-Za-z0-9\-]+$`) | Anonymised research participant identifier |
| `study_week` | Categorical ("Week 1" – "Week 6") | Observation week index |
| `ai_study_hours` | Float ($0.0 \le h \le 168.0$) | Weekly study hours involving active Generative AI assistance |
| `independent_study_hours` | Float ($0.0 \le h \le 168.0$) | Weekly study hours completed without direct AI assistance |
| `workload_pressure` | Categorical (Low, Moderate, High) | Self-reported academic workload/deadline pressure |
| `learning_activity` | Categorical (7 academic activities) | Dominant learning activity for the study week |
| `study_methods` | Multi-select categories | Self-reported study methods; weekly category counts can overlap |
| `perceived_productivity` | Five ordered self-report categories | Perceived weekly productivity, not objective performance |
| `prompt_count` | Integer ($0 \le n \le 2000$) | Weekly count of academic GenAI prompts (no raw text stored) |
| `prompt_purpose` / `other_prompt_purposes` | Categorical, multi-select | Primary and additional academic prompt purposes |
| `prompt_detail` | Integer rating (1–5) | Self-reported prompt detail/specificity; not a text-derived complexity score |

### Methodological Boundaries and Pipeline Architecture

A strict boundary exists between prototype data validation and empirical longitudinal analytics:

```
┌────────────────────────────────────────────────────────┐
│           Weekly Diary Data Collection Layer           │
│  - Repeated weekly exports, Weeks 1–6                   │
│  - Consistent pseudonymous participant reference        │
└───────────────────────────┬────────────────────────────┘
                            │ Weekly Excel import and cleaning
                            ▼
┌────────────────────────────────────────────────────────┐
│          Longitudinal Research Dataset Boundary        │
│  - Consolidates every available weekly export          │
│  - Includes only rows with confirmed research consent   │
│  - Excludes rows without a participant reference       │
│  - Keeps first duplicate participant-week row          │
│  - Harmonises equivalent survey category labels        │
│  - Does not copy optional free-text examples            │
└───────────────────────────┬────────────────────────────┘
                            │ Rebuilt clean and feature datasets
                            ▼
┌────────────────────────────────────────────────────────┐
│           Behavioural Indicator Generation             │
│  - Weekly AI / independent study-hour shares            │
│  - Prompt counts, purposes, study methods, productivity │
│  - Self-reported prompt-detail rating (1–5)             │
│  - Descriptive within-participant study-share change    │
└───────────────────────────┬────────────────────────────┘
                            │ Weekly aggregate data
                            ▼
┌────────────────────────────────────────────────────────┐
│          Workload Comparison & Dashboard                │
│  - AI hours and prompt counts by reported pressure      │
│  - Repeated-week comparisons when a participant repeats│
│  - Pooled and participant-median study-share summaries  │
│  - Per-measure usable-response coverage by week          │
│  - Labels non-consecutive observation comparisons       │
└───────────────────────────┬────────────────────────────┘
                            │ Descriptive visualisations
                            ▼
┌────────────────────────────────────────────────────────┐
│         Dashboard Presentation Layer (/component3/)    │
│  - Refreshes as each weekly file is added               │
│  - Separates baseline summaries from repeat-week shifts │
│  - Does not infer causation or validated psychometrics  │
└────────────────────────────────────────────────────────┘
```

> **Research Integrity Principle:** The weekly-record form sends entries to the validation endpoint and stores valid entries only in browser-local storage for separate, participant-tabbed preview charts; the server does not persist them, and they are not merged with the imported weekly-export dataset. Clearing browser-entered data does not affect imported-data charts. Empirical dataset charts continue to use the weekly exports. The study-pattern shift is a descriptive average absolute percentage-point change in study shares, not a validated psychometric scale. Workload comparisons are descriptive associations, not a causal or composite deadline-spike score. Optional free-text prompt examples are not copied into the analytical dataset.

Weekly imports require an explicit “Yes, I agree” response when the export contains the consent question. For follow-up exports without that question, participant codes must match a code confirmed in an earlier consent-bearing export; unmatched participants are excluded, and an export without either consent source fails closed. Activity and prompt-purpose responses are mapped to canonical dashboard categories without merging distinct presentation and “semester just started” activity responses. The weekly coverage table reports usable responses against all imported participant-week records; zero-total-hour rows are unavailable for study-share calculations rather than being treated as missing hours. Cohort study-share lines remain weighted by reported hours, with participant-level medians available in chart tooltips. Shift comparisons are labelled with the previous and current observed weeks so skipped collection weeks are visible.

---

## Component 4 Architecture – Cognitive Engagement & Learning Retention Evaluation

### Experimental Protocol and Conditions

Component 4 evaluates writing output quality, cognitive effort, psychological ownership, and knowledge retention across two controlled writing conditions:
- **Condition A (Brain-Only Writing):** Student completes academic writing without Generative AI assistance.
- **Condition B (GenAI-Assisted Writing):** Student completes academic writing with permitted Generative AI assistance.

### Counterbalancing Protocol

To isolate treatment effects from ordering and topic confounding, a counterbalancing design is employed:
- **Sequence A:** Brain-only condition first, followed by GenAI-assisted condition.
- **Sequence B:** GenAI-assisted condition first, followed by brain-only condition.

Topic equivalence and washout intervals are enforced between sessions.

### Prototype Experimental Session Record Schema

| Variable | Type / Constraints | Description |
|---|---|---|
| `participant_reference` | String (2–20 chars, `^[A-Za-z0-9\-_]{2,20}$`) | Anonymised research participant identifier |
| `experimental_condition` | Categorical ("Brain-only writing", "GenAI-assisted writing") | Assigned experimental writing condition |
| `condition_order` | Categorical ("Brain-only first", "GenAI-assisted first") | Counterbalanced order assignment |
| `session_stage` | Categorical ("Writing task", "Immediate recall", "Ownership / cognitive effort", "Delayed recall") | Session experimental stage |
| `task_reference` | String (2–20 chars, `^[A-Za-z0-9\-_]{2,20}$`) | Anonymised writing task reference code |
| `consent_confirmed` | Boolean (`True`) | Explicit confirmation of research consent |

### Analytical Pipeline and Research Integrity Boundaries

A multi-stage architecture separates session metadata validation from subsequent NLP, rubric, and recall analytics:

```
┌────────────────────────────────────────────────────────┐
│         Controlled Experimental Session Layer          │
│  - Anonymised session metadata validation              │
│  - Zero raw essay text persistence in prototype        │
│  - Ethical consent verification                        │
└───────────────────────────┬────────────────────────────┘
                            │ Validated session records
                            ▼
┌────────────────────────────────────────────────────────┐
│        Anonymised Corpus Preprocessing Pipeline        │
│  - Text sanitisation and lemmatisation                 │
│  - spaCy dependency parsing & NLTK text processing    │
│  - Rater anonymisation for rubric scoring              │
└───────────────────────────┬────────────────────────────┘
                            │ Preprocessed data
                            ▼
┌────────────────────────────────────────────────────────┐
│          Multi-Branch Analytical Engine                │
│  - NLP Feature Extraction (TTR, readability, cosine)   │
│  - Independent Human Rubric Scoring (inter-rater kappa)│
│  - Immediate & Delayed Recall Assessment               │
│  - Psychological Ownership & Cognitive Effort Scales   │
└───────────────────────────┬────────────────────────────┘
                            │ Multi-modal measures
                            ▼
┌────────────────────────────────────────────────────────┐
│          Paired Condition Comparison Engine            │
│  - Within-participant paired difference testing        │
│  - Effect size estimation (Cohen's d) & 95% CIs        │
│  - Output quality vs. retention dissociation analysis  │
└───────────────────────────┬────────────────────────────┘
                            │ Validated empirical findings
                            ▼
┌────────────────────────────────────────────────────────┐
│         Dashboard Presentation Layer (/component4/)    │
│  - Interactive prototype session validation            │
│  - Condition comparison and analytical results         │
│    displayed only after experimental validation        │
└────────────────────────────────────────────────────────┘
```

> **Methodological Principle & Research Integrity Rule:** **Better writing output does not automatically imply better learning or retention.** High surface fluency produced by GenAI assistance must be decoupled from genuine conceptual integration and delayed recall.  
> **Prototype session validation is NOT experimental outcome analysis.** The `/api/component4/validate-session` endpoint validates the structural integrity of session metadata; it does not grade writing, evaluate recall, calculate NLP metrics, or persist participant data.

---

## Dashboard Integration (planned)

Once all four components have been analysed, their outputs will be surfaced
in the shared research dashboard at `/dashboard`:

- **Component 1**: Risk prediction distributions, SHAP feature importance charts
- **Component 2**: SEM path diagrams, fit indices (CFI, RMSEA, SRMR)
- **Component 3**: AI/independent study trend curves, prompt behaviour heatmaps
- **Component 4**: Writing quality comparisons, recall score summaries

> ⚠️ No real findings are presented in the current prototype.
> All analytical content will reflect actual research results after
> data collection is complete.

---

## Technology Decisions

| Concern | Choice | Rationale |
|---------|--------|-----------|
| Web framework | Flask | Lightweight, suitable for research prototype |
| Frontend | HTML5 + CSS3 + Vanilla JS | No framework overhead; Chart.js added later |
| ML pipeline | scikit-learn (1.7.1), joblib, LinearSHAP | Version 4 Ridge pipeline, threshold calibration, and exact explainability |
| SEM | R / lavaan | Standard academic SEM tool |
| NLP | NLTK, spaCy | Well-documented, research-grade |
| Database | SQLite (planned) | Sufficient for prototype scale |
| Data format | CSV / Pandas DataFrames | Flexible, notebook-compatible |

---

## Framework Integration Layer (Feature 007)

### Shared Governance Layer

A shared `app/services/framework/` package provides governance metadata across all four
components. It does **not** implement a combined model or produce cross-component scores.

```
app/services/framework/
├── __init__.py        # Package exports
├── registry.py        # COMPONENT_REGISTRY + FRAMEWORK_SPECIFICATION
└── status_service.py  # FrameworkStatusService (direct import, no HTTP)
```

### Data Source Mapping

Each component draws from a distinct, independent data source:

| Component | Data Source |
|-----------|-------------|
| C1 – Cognitive Offloading | Psychometric behaviour survey |
| C2 – Trust & Verification | Likert-scale psychometric survey |
| C3 – Study Patterns | Weekly self-report study diaries |
| C4 – Engagement & Retention | Controlled writing experiments |

No single combined dataset is used.

### Component Boundaries

Each component's service layer is strictly self-contained:

- `app/services/cognitive_offloading/` – C1 Version 4 inference service (Component1IntegrationServiceV4), model service singleton, and validation
- `app/services/sem_analysis/` – C2 SEM status + result stub
- `app/services/longitudinal/` – C3 analysis stub + validation
- `app/services/retention/` – C4 retention stub + session validation
- `app/services/framework/` – Integration governance (reads from above, no HTTP)

### Analytical Independence Enforcement

- No method exists to produce a combined participant score.
- `FRAMEWORK_SPECIFICATION["single_combined_model"] = False`
- `FRAMEWORK_SPECIFICATION["overall_score_available"] = False`
- `FrameworkStatusService.get_status()` returns per-component readiness only.
- Integration principle: **Complementary Evidence** — independent outputs interpreted
  together for holistic understanding, never mathematically aggregated.

### Output Boundaries

| Component | Output Type | Combined? |
|-----------|-------------|-----------|
| C1 | Risk classification + SHAP attribution | No |
| C2 | SEM path coefficients + factor loadings | No |
| C3 | Temporal trend curves + prompt profiles | No |
| C4 | NLP metrics + recall scores + effect sizes | No |
| Framework | Per-component readiness metadata | N/A – no aggregation |

### Evidence Integration Layer

The `GET /framework/` page renders all four component outputs side-by-side once
analysis is available. The integration layer:

- Never applies cross-component classification rules.
- Never computes a combined score or overall risk level.
- Reads component service readiness via direct Python import only.
- Does **not** make HTTP requests to the application's own APIs.

### Dashboard Presentation Layer

The research overview dashboard (`GET /dashboard`) and integration page (`GET /framework`) provide clear, accessible visualization of the four independent components:

- **Above-the-fold component clarity:** Project ID, prototype status, and immediate visibility of all 4 components.
- **Presentation Mode:** Query-based (`?presentation=1`) or interactive toggle in the header. Hides navigation clutter, widens content container, and increases typography scale for projector visibility during academic reviews and supervisor evaluations.
- **No Mathematical Aggregation:** The presentation layer strictly respects component boundaries. No overall student score, combined AI index, or cross-component decision matrix is computed.

---

## Reliability, Security & Deployment Layer (Feature 008)

### Application Lifecycle & Request Architecture

Incoming HTTP requests are processed through a structured application pipeline:

```
Request -> WSGI Server (Gunicorn / Flask) -> Flask App Factory (create_app)
        -> Blueprints (main, framework, component1-4, api_*)
        -> Response -> after_request (Security Headers + API Cache-Control)
        -> Client Browser / API Consumer
```

### Security & Cache Headers

Every outgoing response is automatically augmented in `app/__init__.py` with protective headers:

- `X-Content-Type-Options: nosniff` &mdash; Prevents MIME-type sniffing.
- `X-Frame-Options: SAMEORIGIN` &mdash; Protects against clickjacking.
- `Referrer-Policy: strict-origin-when-cross-origin` &mdash; Limits referrer leakage.
- `Cache-Control: no-store, no-cache, must-revalidate, max-age=0` &mdash; Applied to all `/api/*` endpoints to prevent stale prototype demo states from caching in evaluators' browsers.

### Error Handling Architecture

Custom error handlers intercept HTTP 404 and 500 conditions:

- **Web Requests:** Render academic error templates (`errors/404.html`, `errors/500.html`) with clear navigation links back to `/dashboard` and `/framework`.
- **API Requests:** Automatically detect JSON requests (`/api/*` or `Accept: application/json`) and return structured JSON (`{"status": "error", "message": "..."}`).
- **Information Protection:** No internal Python stack traces, file paths, or system details are exposed in error responses.

### Health Check Endpoint

- **Route:** `GET /health`
- **Output:** Lightweight JSON payload indicating application health and project ID (`J26-DS-310`).
- **Purpose:** Cloud health checks, container readiness probes, and local hosting verification. Excludes participant data, research models, and environment secrets.

### Configuration & Environment Boundary

Application environments are isolated using Python class-based configurations in `app/config.py`:

- `DevelopmentConfig` &mdash; Local development with debug mode enabled.
- `TestingConfig` &mdash; Automated test runner configuration with `TESTING = True`.
- `ProductionConfig` &mdash; Hardened configuration with debugging disabled.
- `.env.example` &mdash; Template environment file documenting necessary variables without credentials.

### WSGI Deployment Entry Points

- `app.py` &mdash; Local development entry point (`python app.py`).
- `wsgi.py` &mdash; Standard WSGI production entry point (`gunicorn wsgi:app`).
- `app:app` &mdash; Package-level WSGI access via PEP 562 module `__getattr__` (`gunicorn app:app`).

---

*Component 1 review, 31 December 2026. V4 remains the default. V5 is restricted to the local demonstration.*

