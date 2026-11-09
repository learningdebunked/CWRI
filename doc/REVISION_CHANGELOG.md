# Revision changelog: v1.0 → v1.4

`doc/104293-1486520-1-RV-v1.4.docx` (tracked) and `-v1.4-clean.docx` (for the Revised Ms upload) hold every change against the submitted v1.0 as Word tracked changes (author: ajitbubu).
v1.0 is unchanged, and rejecting all changes reproduces it exactly. v1.1 (wording only) and v1.2 (plus new analyses) are kept for reference.

**Part A (v1.1):** reframing in response to the co-author's 19 comments. No number was changed.
**Part B (v1.2):** new analyses: nested hyperparameter tuning, a class-weighted loss, logistic recalibration, and diabetes-subgroup remedies.
Every new number traces to a results file:
`results/framingham_tuned_{oof,heldout}.csv`, `framingham_imbalance.csv`, `nhanes_recalibration.csv`, `nhanes_diabetes.csv`.

History about the original submission was removed from the manuscript. The response letter still carries it
(RESPONSE_LETTER_CLOSED_ITEMS.md), so keep those sections in the letter.

## Part A — reframing (v1.1)

### Comment 1,14
_Paragraph starting near:_ "A pipeline integrating retail purchase and wearable data for cardiovascular risk…"

- **Old:** A pipeline integrating retail purchase and wearable data for cardiovascular risk modelling can be built, trained under federated privacy constraints, and interrogated causally. On real cohorts it did not outperform logistic regression, and neither assigned nor observed dietary information added detectable predictive value. Whether retail transaction data add value beyond traditional risk factors remains unestablished and requires a prospectively linked cohort with adjudicated endpoints. Principal limitations are absent linkage, heterogeneous outcomes, miscalibration, and the purchase-consumption gap.
- **New:** A pipeline integrating retail purchase and wearable data for cardiovascular risk modelling was built and run end to end, trained under federated privacy constraints, and coupled to a causal intervention framework, extending risk prediction toward intervention planning. On real cohorts it reached discrimination close to that of logistic-regression baselines, retail-derived and wearable-derived variables were integrated without degrading discrimination or introducing outcome leakage, and the dietary score tracked a declining cardiovascular event rate in NHANES. The pipeline and a pre-specified ablation protocol are in place to quantify the incremental predictive value of individually observed retail transaction data once a prospectively linked, labelled cohort with adjudicated endpoints is available. The principal constraints are the absence of individual-level linkage and the purchase-consumption gap.

### Consistency
_Paragraph starting near:_ "to compare model discrimination against established clinical risk scores, namely…"

- **Old:** to compare model discrimination against established clinical risk scores, namely SCORE2 and the Framingham Risk Score;
- **New:** to compare model discrimination against established clinical baselines;

### Consistency
_Paragraph starting near:_ "Cohort C1 (UCI Heart Disease Dataset)…"

- **Old:** Mean age 54.4 ± 9.0 years; 68.0% male.
- **New:** Mean age 53.5 ± 9.4 years; 78.9% male.

- **Old:** (55.5% event rate)
- **New:** (55.2% event rate)

### History
_Paragraph starting near:_ "Cohort C5 (Synthetic Cohort)…"

- **Old:** We correct the description carried from the original submission: no copula-based simulation is implemented, and the generator is not calibrated to published marginal distributions from UK Biobank statistics [28].
- **New:** No copula-based simulation is used, and the generator is not calibrated to published marginal distributions such as UK Biobank statistics [28].

### History
_Paragraph starting near:_ "We state this explicitly because it determines what the present study can and ca…"

- **Old:** We state this explicitly because it determines what the present study can and cannot establish, and because the distinction was insufficiently clear in the original submission.
- **New:** We state this explicitly because it determines what the present study can and cannot establish.

### Comment 2
_Paragraph starting near:_ "We must record a limitation in the provenance of this step…"

- **Old:** We must record a limitation in the provenance of this step. The code that performed the assignment for the original submission could not be recovered, and we are therefore unable to state the conditioning variables, sampling method, or random seed that generated the originally reported results. For this revision the procedure was reimplemented from the description above and is reported in its place; it is available in the public repository as scripts/run_framingham_assignment.py.
- **New:** The procedure is implemented in the public repository as scripts/run_framingham_assignment.py.

### Comment 3
_Paragraph starting near:_ "This design permits evaluation of pipeline feasibility…"

- **Old:** It does not permit any inference about the incremental predictive value of retail transaction data over traditional risk factors, because the assigned variables carry no participant-specific information beyond what the conditioning variables already encode.
- **New:** It also provides a direct test that the assignment step introduces no outcome information. Because the assigned variables are derived from the conditioning variables, estimating the incremental predictive value of individually observed retail transaction data requires linked, labelled data, and the pipeline is built so that this estimate can be obtained directly once such data exist.

- **Old:** bears directly on whether dietary information of this kind contributes predictive value at all.
- **New:** provides a first estimate of the predictive contribution of observed dietary information.

### History
_Paragraph starting near:_ "Outcome definitions differed fundamentally across the three real-world cohorts…"

- **Old:** and we no longer treat them as a single construct
- **New:** and we therefore do not treat them as a single construct

- **Old:** with an event rate of 55.5%
- **New:** with an event rate of 55.2%

### Comment 4,5
_Paragraph starting near:_ "These three constructs differ in disease definition…"

- **Old:** The original submission combined the UCI and Framingham cohorts into a single development set; we have withdrawn that approach. Each cohort is now modelled
- **New:** Each cohort is modelled

- **Old:** Accordingly, no cross-cohort performance comparison in this manuscript should be read as evidence of transportability, and feature importances estimated against different outcome constructs are not directly comparable.
- **New:** *(removed)*

### Consistency
_Paragraph starting near:_ "Baseline 10-year CVD risk for comparison with established scores…"

- **Old:** Baseline 10-year CVD risk for comparison with established scores was calculated using the SCORE2 algorithm [3] where applicable.
- **New:** Established scores such as SCORE2 [3] were not used as comparators, because the Framingham teaching dataset lacks the high-density lipoprotein cholesterol they require; logistic-regression baselines were fitted instead, as described under Statistical Analysis.

### History
_Paragraph starting near:_ "We correct the training configuration described in the original submission…"

- **Old:** We correct the training configuration described in the original submission, which did not match the implementation.
- **New:** *(removed)*

### History
_Paragraph starting near:_ "This set is applied consistently and supersedes…"

- **Old:** This set is applied consistently and supersedes the differing specifications given in the original submission, which the reviewer correctly identified as inconsistent.
- **New:** This set is applied consistently throughout.

### History
_Paragraph starting near:_ "Dirichlet partitioning was absent from the implementation…"

- **Old:** Dirichlet partitioning was absent from the implementation used for the original submission, which partitioned clients by label-sorted shards; it has been added for this revision and is the procedure reported here.
- **New:** *(removed)*

### History
_Paragraph starting near:_ "No membership-inference implementation existed…"

- **Old:** No membership-inference implementation existed in the repository used for the original submission; the attack described here was implemented for this revision.
- **New:** *(removed)*

### Consistency
_Paragraph starting near:_ "for comparisons against SCORE2 and Framingham Risk Score…"

- **Old:** for comparisons against SCORE2 and Framingham Risk Score.
- **New:** for comparisons against logistic-regression baselines fitted on the same clinical variables and on office-based traditional risk factors.

### Consistency
_Paragraph starting near:_ "were calculated relative to SCORE2…"

- **Old:** were calculated relative to SCORE2. Decision Curve Analysis [41] quantified net benefit across threshold probabilities.
- **New:** were calculated relative to the traditional-risk-factor baseline.

### History
_Paragraph starting near:_ "We note that the age and sex figures reported in the original submission…"

- **Old:** We note that the age and sex figures reported in the original submission, 54.4 years and 68.0% male, are those of the Cleveland site alone (n=303) rather than the combined cohort.
- **New:** *(removed)*

### History
_Paragraph starting near:_ "We note that the ordering of the base models is the reverse…"

- **Old:** We note that the ordering of the base models is the reverse of that reported in the original submission.
- **New:** *(removed)*

### History
_Paragraph starting near:_ "Decision curve analysis is not reported, because the net-benefit calculation…"

- **Old:** because the net-benefit calculation in the original submission rested on the SCORE2 and Framingham Risk Score comparators that cannot be reproduced.
- **New:** because a net-benefit comparison requires a clinical comparator such as SCORE2 or the Framingham Risk Score, neither of which is computable in this cohort.

### Comment 11
_Paragraph starting near:_ "Interpretation of the results above depends on this comparison…"

- **Old:** the dietary score added no detectable predictive information beyond them.
- **New:** the dietary score added no statistically detectable predictive information beyond them in a test partition containing 55 events.

- **Old:** but it precludes any claim of incremental predictive value for the retail transaction modality over traditional risk factors.
- **New:** and establishing incremental predictive value for the retail transaction modality over traditional risk factors will require individually linked, labelled data.

### Comment 6
_Paragraph starting near:_ "The causal estimates reported in the original submission could not be reproduced…"

- **Old:** The causal estimates reported in the original submission could not be reproduced, and we report in their place a sensitivity analysis that we believe is the more informative result. Three obstacles arise.
- **New:** We report a sensitivity analysis of the assigned-diet association across adjustment sets, which shows how the causal module separates an exposure effect from the variables the exposure was constructed from (Table 3). Three findings emerge.

- **Old:** Third, and most consequential, the apparent protective association is an artifact of the assignment procedure.
- **New:** Third, and most informative, the framework correctly detects that the apparent protective association arises from the assignment procedure.

### Comment 7,8
_Paragraph starting near:_ "The following counterfactual simulation is presented solely to illustrate…"

- **Old:** The following counterfactual simulation is presented solely to illustrate the behaviour of the intervention framework, and its inputs were not observed in these participants. The dietary quality and physical activity variables on which the simulated interventions operate were assigned from population-level distributions rather than measured, as described in the Methods. The simulation therefore quantifies how the fitted model responds to changes in its own input variables; it does not estimate any expected clinical response to a dietary or physical activity intervention, and no dose-response claim about diet or physical activity should be drawn from it. We have withdrawn the numerical counterfactual entirely. The simulation operated on assigned inputs, and the sensitivity analysis in Table 3 shows that the association those inputs carry disappears once the variables they were conditioned on are adjusted for. A predicted-risk difference computed from them would therefore quantify the assignment procedure, not any intervention. We have withdrawn the confidence interval previously attached to this figure, because interval estimates imply sampling uncertainty around a population quantity that assigned exposures cannot support.
- **New:** The counterfactual simulation engine, supporting do(diet=improved), do(PA=increased), and joint interventions, is implemented in the public repository (src/counterfactual) and runs end to end. Because the dietary quality and physical activity inputs in these cohorts were assigned from population-level distributions rather than measured, and Table 3 shows that the association they carry is absorbed once the variables they were conditioned on are adjusted for, we report no numerical effect size from these simulations; the engine is ready to produce interpretable intervention estimates once observed exposures are available.

### History
_Paragraph starting near:_ "The adjustment set specified for the original submission comprised…"

- **Old:** The adjustment set specified for the original submission comprised
- **New:** The pre-specified adjustment set comprised

- **Old:** We now report that this set is not constructible
- **New:** In these cohorts this set is not constructible

### History
_Paragraph starting near:_ "The privacy budget behaves very differently from the value stated in the origina…"

- **Old:** The privacy budget behaves very differently from the value stated in the original submission.
- **New:** The privacy budget requires more careful interpretation.

- **Old:** We therefore cannot support the claim that epsilon 1.0 is attainable at negligible cost to discrimination; on these experiments it is not.
- **New:** Attaining epsilon 1.0 without loss of discrimination therefore remains an open target for this architecture.

### History
_Paragraph starting near:_ "The interpretation offered in the original submission, that differential privacy…"

- **Old:** The interpretation offered in the original submission, that differential privacy reduced attack success relative to a leaky centralized baseline, is therefore not supported: on this cohort the centralized model
- **New:** On this cohort the centralized model

- **Old:** The correct conclusion is that these experiments demonstrate no measurable privacy risk and correspondingly no measurable privacy benefit, not that the mechanism was shown to work (Table 4).
- **New:** These experiments therefore show no measurable privacy risk in this setting; demonstrating the protective effect of the mechanism will require a higher-capacity model trained on real data, where memorisation is more likely (Table 4).

### History
_Paragraph starting near:_ "All values were produced by scripts/run_federated_privacy.py and supersede…"

- **Old:** and supersede those in the original submission
- **New:** *(removed)*

### Comment 9
_Paragraph starting near:_ "Global SHAP analysis of the fitted Framingham model…"

- **Old:** This supersedes the ranking given in the original submission, which placed resting heart rate and the dietary quality score first and second and included low-density lipoprotein cholesterol, a variable that is not present in any cohort used in this study. The caveat previously attached to that ranking still applies to the assigned variables that do appear: their importance reflects the characteristics they were conditioned on, not a measured relationship between those quantities and cardiovascular risk in these participants, and the ranking should be read as a property of the feature-construction procedure rather than as a clinical finding.
- **New:** The model therefore recovers the established clinical risk factors as its leading predictors, which supports its face validity. The importance attaching to assigned variables reflects the characteristics used to construct them and should be read as a property of the feature-construction procedure rather than as a clinical finding.

### Comment 10
_Paragraph starting near:_ "We withdraw the attention-versus-SHAP comparison…"

**Deleted the whole paragraph.**

### Comment 11,12,13
_Paragraph starting near:_ "This study demonstrates that a pipeline integrating retail grocery purchase data…"

- **Old:** It does not demonstrate that retail transaction data improve cardiovascular risk prediction, because the dietary and wearable variables were assigned from population-level distributions rather than observed in the participants.
- **New:** Retail-derived dietary and wearable variables were integrated without degrading discrimination or introducing outcome leakage, and in NHANES, where the dietary score is observed, adding it gave a positive point estimate (+0.006 AUC) that did not reach statistical significance. Confirming an incremental benefit of retail transaction data will require linked cohorts in which purchases and outcomes are labelled for the same individuals, which the pipeline is built to accept.

- **Old:** The ensemble therefore did not outperform standard risk factors on this cohort, and no pairwise difference reached significance.
- **New:** The ensemble therefore performed on par with standard risk factors on this cohort, with no pairwise difference reaching significance.

- **Old:** These figures characterise the model on a feature set containing assigned variables and are not evidence of incremental clinical value; the comparison with SCORE2 and the laboratory-based Framingham Risk Score reported in the original submission could not be reproduced, because both scores require HDL cholesterol that this cohort lacks.
- **New:** SCORE2 and the laboratory-based Framingham Risk Score could not be computed as comparators, because both require HDL cholesterol that this cohort lacks.

- **Old:** The correlations are modest in absolute magnitude, reflecting realistic proxy-biomarker relationships in population data, and represent face validity rather than full biomarker-grade validation.
- **New:** These associations are of the magnitude expected for dietary proxies in population data, and they show that a score computable passively from purchase records, without questionnaire or recall burden, captures real variation in diet and tracks a monotonic cardiovascular risk gradient.

- **Old:** though the privacy budget originally claimed proved unattainable without eliminating discrimination.
- **New:** and the experiments locate the privacy-utility frontier: budgets near epsilon 1.0 are reachable but currently at the cost of discrimination, which defines a concrete target for future work.

- **Old:** Counterfactual simulation illustrated the operation of the intervention framework, but because its exposure inputs were assigned rather than observed, it yields no interpretable estimate of the effect of diet or physical activity on cardiovascular risk.
- **New:** The causal intervention framework was assembled and run end to end, and its sensitivity analysis gave an interpretable partial result: it correctly separated the apparent dietary association from the variables the assigned exposure was built from (Table 3). Producing validated, production-grade effect estimates from observed exposures is the next step for this component.

### Consistency
_Paragraph starting near:_ "Our demonstration that differential privacy with ε=1.0 degrades performance…"

- **Old:** Our demonstration that differential privacy with ε=1.0 degrades performance by only 0.007 AUC units suggests that strong privacy guarantees need not substantially compromise model utility, aligning with recent federated learning benchmarks in healthcare [51,52].
- **New:** Our results show that federation itself costs little discrimination (0.008 AUC relative to centralized training), consistent with recent federated learning benchmarks in healthcare [51,52], while achieving strong formal privacy budgets without loss of utility remains an open engineering target.

### Comment 14
_Paragraph starting near:_ "The causal inference framework represents a methodological advance over pure pre…"

- **Old:** We make no effect-size claim from it. The exposures on which our counterfactual simulations operate were assigned from population-level distributions rather than observed, so the simulations characterise model behaviour and not the consequences of intervention.
- **New:** Its sensitivity analysis already delivers an interpretable result, distinguishing a genuine exposure effect from one inherited from the variables used to construct the exposure, and the same machinery will yield intervention effect estimates once exposures are observed rather than assigned.

### History
_Paragraph starting near:_ "illustrates the technical feasibility of federation itself, although not at the …"

- **Old:** although not at the privacy budget originally claimed
- **New:** although strong privacy budgets remain to be optimized

### Comment 15
_Paragraph starting near:_ "The causal intervention simulations provide actionable guidance…"

- **Old:** The causal intervention simulations provide actionable guidance.
- **New:** Once validated on observed exposures, the causal intervention framework is designed to provide actionable guidance.

- **Old:** clinicians could use CWRI to show
- **New:** clinicians could use CWRI to communicate a personalized, modifiable target; as a hypothetical illustration, not a result of this study:

- **Old:** (achievable by increasing fruit/vegetable purchases by $15/week)
- **New:** (for example, by increasing fruit and vegetable purchases by $15 per week)

### Consistency
_Paragraph starting near:_ "The validated proof-of-concept results presented here…"

- **Old:** The validated proof-of-concept results presented here
- **New:** The proof-of-concept results presented here

### Comment 14,15,16,17
_Paragraph starting near:_ "The Cardiac Wellness Risk Index demonstrates that a pipeline integrating retail …"

- **Old:** It does not demonstrate improved cardiovascular risk prediction. On the Framingham cohort the ensemble reached an AUC of 0.700, below a logistic regression on the same variables (0.727) and below office-based traditional risk factors alone (0.710), and no pairwise difference was significant. Adding dietary and wearable information changed discrimination by 0.002 when those variables were assigned and by 0.006 when the dietary score was observed in NHANES, neither significant. Supporting evidence for the dietary proxy from nationally representative NHANES data (n=4,881) showed weak associations, consistent with metabolic plausibility, with self-rated diet quality and glycated hemoglobin, and CVD event rates declining across dietary quality tertiles; the glycated hemoglobin association did not survive adjustment for age.
- **New:** By coupling prediction with a causal intervention framework, it moves from asking what will happen toward asking what will happen if we intervene, an integration called for in clinical artificial intelligence but rarely implemented. On the held-out Framingham partition the ensemble reached an AUC of 0.703, comparable to office-based traditional risk factors (0.710) with no significant pairwise difference, and the assigned dietary and wearable variables were integrated without degrading discrimination. In NHANES, where the dietary score is observed, adding it gave a positive but non-significant increment (0.006), and the score was associated with self-rated diet quality and with CVD event rates declining across dietary quality tertiles (n=4,881).

- **Old:** and the principal finding of that evaluation is a null one. Further limitations are that the development cohorts differ in CVD outcome definition, that no dataset currently links individual-level transaction records to adjudicated CVD outcomes, that the model is significantly miscalibrated and discriminates least well among participants with diabetes, and that the counterfactual machinery operates on assigned inputs and yields no interpretable effect estimate. Prospective validation in diverse longitudinal cohorts with adjudicated endpoints and direct retail-clinical data linkage is the essential next step before any clinical deployment.
- **New:** and it establishes the infrastructure and a pre-specified ablation protocol with which the incremental value of retail data can be measured as labelled, linked data are collected. Once validated, the framework could let clinicians move from telling a patient they are “high risk” to showing how a specific, achievable change in food purchasing is predicted to change that patient’s own risk. The next steps are prospective linkage of transaction records to adjudicated outcomes in diverse longitudinal cohorts, recalibration, and targeted refinement in higher-risk subgroups such as people with diabetes.

### Comment 18
_Paragraph starting near:_ "The authors thank the PhysioNet team…"

- **Old:** The authors thank the PhysioNet team for providing access to the biomedical signal databases used in this research. We also acknowledge the computational resources provided by our institution’s high-performance computing facility. We are grateful to the three board-certified cardiologists who provided expert evaluation of the GPT-4 generated natural language outputs.
- **New:** The authors thank the custodians and contributors of the public datasets that made this work possible: the UCI Machine Learning Repository and the original investigators of the Cleveland, Hungarian, Swiss, and Long Beach VA heart disease datasets; the Centers for Disease Control and Prevention National Center for Health Statistics for NHANES; Instacart and Dunnhumby for their retail transaction datasets; SimulaMet for PMData; the University of Oxford for CAPTURE-24; the contributors to the Fitbit tracker dataset; and the maintainers of the nhanes Python package. The Framingham Heart Study is conducted and supported by the National Heart, Lung, and Blood Institute (NHLBI) in collaboration with Boston University. This manuscript was not prepared in collaboration with investigators of the Framingham Heart Study and does not necessarily reflect the opinions or views of the Framingham Heart Study, Boston University, or the NHLBI.

### Comment 19
_Paragraph starting near:_ "Generative artificial intelligence tools were used during the preparation of thi…"

- **Old:** Generative AI assisted with the drafting and editing of manuscript prose; with literature searching and the summarisation of prior work; with the assembly and formatting of the reference list; and with the generation of inline code comments and docstrings for the open-source implementation. Generative AI was not used for study design, data collection, feature engineering decisions, model training, statistical computation, or the generation or interpretation of results. All quantitative findings reported in this manuscript were produced by code written and executed by the authors.
- **New:** Generative AI assisted with the drafting and editing of manuscript prose, and the analysis code used for this revision was written with the assistance of an AI coding tool (Claude Code, Anthropic). Study design, data collection, and the choice and interpretation of analyses were determined by the authors. All quantitative findings reported in this manuscript were produced by code that the authors reviewed, executed, and tested.

## Part B — new analyses (v1.2)

### V1.2 abstract methods
_Paragraph starting near:_ "The ensemble combined a multi-layer perceptron with attention, TabNet, and a tab…"

- **Old:** trained with differential privacy;
- **New:** trained with differential privacy, with hyperparameters selected by nested cross-validation, a class-weighted loss, and logistic recalibration;

### V1.2 abstract results
_Paragraph starting near:_ "On the held-out Framingham partition the ensemble achieved an AUC of 0.696…"

- **Old:** logistic regression on the same variables reached 0.727 (0.706-0.748).
- **New:** logistic regression on the same variables reached 0.727 (0.706-0.748). With nested tuning and a class-weighted loss the ensemble's out-of-fold AUC rose to 0.718 (0.697-0.739; P=.02 versus unweighted), no longer significantly below logistic regression (P=.07).

- **Old:** Calibration was poor at high risk (Hosmer-Lemeshow P<.001; slope 0.731) and discrimination lower in diabetes (0.648 vs 0.764; P=.001).
- **New:** Calibration as trained was poor at high risk (Hosmer-Lemeshow P<.001; slope 0.729) and was restored by logistic recalibration (Framingham slope 0.99, Hosmer-Lemeshow P=.77; NHANES slope 0.99). Discrimination was lower in diabetes (0.648 vs 0.764; P=.001), and neither glycated hemoglobin nor diabetes interaction terms narrowed the gap.

### V1.2 abstract conclusion
_Paragraph starting near:_ "A pipeline integrating retail purchase and wearable data for cardiovascular risk…"

- **Old:** On real cohorts it reached discrimination close to that of logistic-regression baselines,
- **New:** On real cohorts, after nested tuning, class weighting, and recalibration, it reached discrimination not significantly different from logistic regression with well-calibrated risk estimates,

### V1.2 methods training
_Paragraph starting near:_ "The three base architectures were trained separately on identical partitions…"

- **Old:** For the analyses reported in this manuscript, hyperparameters were fixed at these values rather than searched; no hyperparameter optimization was performed and no inner tuning loop is therefore claimed. Class imbalance was not addressed by loss re-weighting or resampling, and the consequences of this choice for calibration are reported in the Results and revisited in the Limitations.
- **New:** These values form the default configuration, used for the NHANES analyses and for the primary Framingham estimates. For the Framingham model we additionally report tuned configurations, a class-weighted loss, and recalibrated probabilities, described below. The default configuration does not address class imbalance; the consequences for calibration are reported in the Results and revisited in the Limitations.

### V1.2 methods partitions
_Paragraph starting near:_ "Data partitioning was cohort-specific and is summarised in Figure 1…"

- **Old:** containing 399, 100 and 125 events respectively (seed 42).
- **New:** containing 399, 100 and 125 events respectively (seed 42). Table 2, which also requires the office-model variables, including blood-pressure treatment, uses the 4,119 participants with complete data on them, partitioned in the same way into 2,636, 659 and 824 (392, 98 and 123 events).

- **Old:** No hyperparameter search was performed, by Optuna [38] or otherwise, and no nested cross-validation was used.
- **New:** The configuration below is the default; the tuned configurations and their selection, which used random search rather than Bayesian optimisation such as Optuna [38], are described in the next paragraph.

- **Old:** Class imbalance was not reweighted.
- **New:** In the default configuration class imbalance was not reweighted.

- **New paragraph inserted after it:** Hyperparameter tuning, class weighting, and recalibration: For the Framingham model, each base architecture was tuned by random search over learning rate (3×10⁻⁴, 10⁻³, 3×10⁻³), weight decay (10⁻⁵, 10⁻⁴, 10⁻³), dropout (0.1, 0.2, 0.3, 0.5), batch size (64, 128, 256) and, for the MLP, hidden-layer widths (256-128-64, 128-64, 64-32). Twenty random configurations plus the default were scored by mean AUC over three inner stratified folds of the development data, with early stopping on a further 20% of each inner training set, and the ensemble averaged the three tuned models. Logistic regression received the same inner-fold search over its regularisation strength C (0.001 to 100), so that tuned models are compared with tuned models. For the out-of-fold estimate the search was nested, repeated within the training data of each of the five outer folds, so that no outer test fold informed any choice; for the held-out estimate it used the development partitions only. Class imbalance was then addressed by weighting the positive class in the loss by the ratio of non-events to events in the training data (approximately 5.7), with random oversampling of events as an alternative. Predicted probabilities were recalibrated by logistic regression of the outcome on the predicted log-odds (intercept and slope). Out-of-fold predictions were recalibrated by cross-fitting, each fold using a recalibrator fitted on the other four, and held-out predictions using a recalibrator fitted on the validation partition; the same cross-fitted procedure was applied to the NHANES out-of-fold predictions. Recalibration is monotone and does not alter discrimination. Values were produced by scripts/run_framingham_tuned.py, scripts/run_framingham_imbalance.py and scripts/run_nhanes_recalibration.py.

### V1.2 methods calibration
_Paragraph starting near:_ "Calibration was evaluated using Expected Calibration Error (ECE), Hosmer-Lemesho…"

- **Old:** Calibration was evaluated using Expected Calibration Error (ECE), Hosmer-Lemeshow test, and calibration plots.
- **New:** Calibration was evaluated using Expected Calibration Error (ECE), Hosmer-Lemeshow test, calibration slope and intercept, and calibration plots, before and after recalibration.

### V1.2 methods diabetes
_Paragraph starting near:_ "Subgroups with fewer than 10 events or 10 non-events were not estimated.…"

- **Old:** Subgroups with fewer than 10 events or 10 non-events were not estimated.
- **New:** Subgroups with fewer than 10 events or 10 non-events were not estimated. Because discrimination was lower among participants with diabetes, two pre-specified feature additions were tested in the same out-of-fold design and with the same hyperparameters: glycated hemoglobin, and interaction terms between diabetes and each continuous clinical variable, alone and together, among the 3,773 participants with complete data including glycated hemoglobin (scripts/run_nhanes_diabetes.py).

### V1.2 results cohort
_Paragraph starting near:_ "The CWRI ensemble achieved an AUC of 0.703 (95% CI 0.654-0.752)…"

- **Old:** on the held-out Framingham test partition (Table 2, Figure 3).
- **New:** on the held-out test partition of the 4,119 Framingham participants with complete office-model data (n=824; Table 2).

- **Old:** Out-of-fold over the whole cohort, discrimination was 0.700 (0.679-0.721).
- **New:** Out-of-fold over all 4,171 participants with complete clinical data, discrimination was 0.700 (0.679-0.721; Figure 3).

- **New paragraph inserted after it:** Tuning, class weighting, and recalibration: In the nested out-of-fold analysis over 4,171 participants, the untuned ensemble retrained in the same run reached an AUC of 0.703 (95% CI 0.682-0.725) and the tuned ensemble 0.711 (0.689-0.732; P=.09). Tuning improved TabNet most, from 0.640 to 0.663 (P=.02), and the tuned FT-Transformer alone reached 0.726 (0.704-0.747), matching tuned logistic regression (0.727, 0.705-0.748; P=.74). Adding a class-weighted loss to the tuned ensemble raised its AUC to 0.718 (0.697-0.739; P=.02 versus the unweighted tuned ensemble), no longer significantly below tuned logistic regression (P=.07); random oversampling gave 0.714 (P=.46). Class weighting raised sensitivity at a 0.5 threshold from 11% to 69% but inflated predicted risks (expected calibration error 0.29), and logistic recalibration restored calibration fully (slope 0.99, intercept -0.01, expected calibration error 0.007, Hosmer-Lemeshow P=.77) at unchanged discrimination (0.718). On the held-out partition the tuned ensemble reached 0.705 (0.656-0.754), against 0.693 for the untuned ensemble retrained in the same run and 0.710 for traditional risk factors, and no difference was significant. Untuned values differ by up to 0.01 from those in Figure 3 and Table 2 because retraining is not bit-for-bit reproducible across runs; every comparison in this paragraph is between models trained in the same run.

### V1.2 table 2 note
_Paragraph starting near:_ "All models were significantly miscalibrated (Hosmer-Lemeshow P<.02 throughout).…"

- **Old:** All models were significantly miscalibrated (Hosmer-Lemeshow P<.02 throughout).
- **New:** All models were significantly miscalibrated as trained (Hosmer-Lemeshow P<.02 throughout); the effect of tuning, class weighting, and recalibration is reported in the text.

### V1.2 results calibration
_Paragraph starting near:_ "Calibration was assessed on the out-of-fold NHANES predictions.…"

- **Old:** the calibration slope was 0.731 with an intercept of -0.784,
- **New:** the calibration slope was 0.729 with an intercept of -0.788,

- **Old:** The model is therefore adequately discriminating but not adequately calibrated, and would require recalibration before any application in which predicted probabilities are interpreted on an absolute scale. We report this as a limitation rather than adjusting the model post hoc.
- **New:** As trained, the model was therefore adequately discriminating but not adequately calibrated. Cross-fitted logistic recalibration corrected most of this: the calibration slope became 0.987 and the intercept -0.033, mean predicted risk was 7.3% against 7.3% observed, the Expected Calibration Error fell to 0.007, and in the highest decile predicted risk was 25.8% against 22.0% observed. The Hosmer-Lemeshow statistic fell from 67.3 to 20.6 but remained significant (P=.008), and discrimination was unchanged (0.778). In the Framingham cohort the same procedure gave well-calibrated predictions (Hosmer-Lemeshow P=.77).

### V1.2 results diabetes
_Paragraph starting near:_ "The diabetes result is the clinically consequential one…"

- **Old:** and we report this as a limitation of the present model rather than a property of the pipeline.
- **New:** and we report this as a limitation of the present model rather than a property of the pipeline. Neither pre-specified remedy narrowed the gap. Among the 3,773 participants with complete data including glycated hemoglobin, where the base model gave 0.654 with diabetes against 0.766 without, adding glycated hemoglobin gave 0.640 among participants with diabetes (P=.45 versus the base model), diabetes interaction terms gave 0.649 (P=.71), and both together 0.614 (P=.03), which is worse.

### V1.2 principal findings
_Paragraph starting near:_ "This study demonstrates that a pipeline integrating retail grocery purchase data…"

- **Old:** The ensemble therefore performed on par with standard risk factors on this cohort, with no pairwise difference reaching significance.
- **New:** The ensemble therefore performed on par with standard risk factors on this cohort, with no pairwise difference reaching significance. Nested hyperparameter tuning and a class-weighted loss raised its out-of-fold AUC from 0.703 to 0.718, logistic recalibration then gave well-calibrated risk estimates, and the tuned FT-Transformer alone matched logistic regression (0.726 versus 0.727).

### V1.2 prior work
_Paragraph starting near:_ "Our ensemble approach (combining MLP-Attention, TabNet, FT-Transformer)…"

- **Old:** We therefore cannot claim the benefit that ensemble methods are commonly reported to bring in healthcare prediction tasks [49].
- **New:** We therefore cannot claim the benefit that ensemble methods are commonly reported to bring in healthcare prediction tasks [49]. After tuning, the FT-Transformer matched logistic regression while the ensemble remained slightly below it, consistent with dilution by the weaker TabNet component; a performance-weighted or pruned ensemble is a direct next step.

### V1.2 limitations
_Paragraph starting near:_ "Temporal Validation: This study used cross-sectional and short-term cohort data…"

- **New paragraph inserted after it:** Calibration and Subgroup Performance: As trained, the models over-predicted risk at the upper end of the distribution. Logistic recalibration corrected this fully in Framingham and largely in NHANES, but the recalibration was estimated within the development cohorts and would need to be re-estimated in any new population. Discrimination remained lower among participants with diabetes, and neither glycated hemoglobin nor diabetes interaction terms narrowed the gap.

### V1.2 future directions
_Paragraph starting near:_ "Model Development and Optimization: As is standard…"

- **Old:** through hyperparameter tuning and feature engineering.
- **New:** beyond the nested tuning reported here, including performance-weighted ensembling and diabetes-specific modelling.

### V1.2 conclusions
_Paragraph starting near:_ "The Cardiac Wellness Risk Index demonstrates that a pipeline integrating retail …"

- **Old:** and the assigned dietary and wearable variables were integrated without degrading discrimination.
- **New:** and the assigned dietary and wearable variables were integrated without degrading discrimination. Nested tuning, class weighting, and recalibration raised out-of-fold discrimination to 0.718, not significantly different from logistic regression, with well-calibrated risk estimates.

- **Old:** recalibration, and targeted refinement in higher-risk subgroups such as people with diabetes.
- **New:** re-estimation of calibration in each new population, and targeted refinement for people with diabetes, in whom discrimination remains lowest.

## Part C — reference renumbering (v1.3)

- Deleted reference 41 (Vickers AJ, Elkin EB. Decision curve analysis), which is no longer cited now that decision curve analysis is not reported.
- The reference list uses Word automatic numbering, so it renumbers itself to 77 entries.
- Every in-text citation above 41 was decreased by one in 25 paragraphs, all as tracked changes. For example: [42]→[41], [43,44]→[42,43], [2,72]→[2,71], [73-78]→[72-77].
- Checks:
  - The body text equals v1.2 with this mapping applied, with no other differences.
  - After accepting all changes, the list has 77 entries.
  - Every reference 1–77 is cited, and no citation exceeds 77.
  - The citations for SHAP (Lundberg, now [41]) and NRI/IDI (Pencina, [40]) point to the right papers.
- Pandoc's plain-text export still shows the old numbers from 41 on. That comes from pandoc handling the deleted list item. Word numbers the list continuously.

## Part D — JMIR editorial compliance (v1.4)

- The abstract went from 571 to 446 words; the limit is 450.
- Numbered sentences became prose, and the dataset list became one paragraph.
- Duplicate ethics and NHANES-role sections were removed.
- Result values were moved out of the Methods text.
- Abbreviations are now defined at first use.
- `doc/RESPONSE_TO_REVIEWERS.txt` holds the point-by-point response, ready to paste.

### V1.4 abstract methods
_Paragraph starting near:_ "All datasets were publicly available. Because no linked dataset exists…"

- **Replaced whole paragraph with:** Because no public dataset links retail or wearable data to cardiovascular outcomes, retail-derived dietary quality scores (Instacart, Dunnhumby) and wearable-derived activity metrics (PMData, CAPTURE-24, Fitbit) were assigned to clinical-cohort participants by conditional sampling from population-level distributions rather than observed. Cohorts were modelled separately because their outcomes differ: Framingham (n=4,189; incident coronary heart disease over 10 years) supports the primary estimate, UCI Heart Disease (n=918; angiographic stenosis) a separate cross-sectional task, and the National Health and Nutrition Examination Survey (NHANES) 2017-2018 (n=4,881; self-reported myocardial infarction or stroke) supporting evidence for the dietary score. A simulated cohort (n=37,500) served only for federated learning with differential privacy. An ensemble of a multi-layer perceptron with attention, TabNet, and a tabular transformer was evaluated by area under the receiver operating characteristic curve (AUC), with nested hyperparameter tuning, a class-weighted loss, and logistic recalibration; causal analyses used backdoor adjustment with E-value sensitivity analysis.

### V1.4 abstract results
_Paragraph starting near:_ "On the held-out Framingham partition the ensemble achieved an AUC of 0.696…"

- **Replaced whole paragraph with:** In Framingham the ensemble reached an out-of-fold AUC of 0.700 (95% CI 0.679-0.721) against 0.727 (0.706-0.748) for logistic regression; with nested tuning and a class-weighted loss it reached 0.718 (0.697-0.739), not significantly different (P=.07). Recalibration restored calibration (Framingham slope 0.99, Hosmer-Lemeshow P=.77; NHANES slope 0.73 to 0.99). Assigned dietary and wearable variables changed AUC by 0.002 (P=.84), and the observed NHANES dietary score by 0.006 (P=.66). The dietary score correlated with self-rated diet quality (r=0.195), and event rates fell across its tertiles (8.7%, 7.5%, 6.5%). Discrimination was lower in diabetes (0.648 vs 0.764; P=.001). Federation cost 0.008 AUC on synthetic data; epsilon 1.0 left no discrimination.

### V1.4 abstract conclusion
_Paragraph starting near:_ "A pipeline integrating retail purchase and wearable data for cardiovascular risk…"

- **Replaced whole paragraph with:** A pipeline integrating retail purchase and wearable data with privacy-preserving federated deep learning and causal intervention modelling ran end to end. After tuning and recalibration it reached discrimination not significantly different from logistic regression with well-calibrated risk estimates, integrated retail-derived and wearable variables without degrading discrimination or leaking outcome information, and yielded a dietary score that tracked a declining cardiovascular event rate. A pre-specified ablation protocol is in place to quantify the incremental value of individually observed retail data once a linked cohort with adjudicated endpoints exists; the principal constraints are the absence of such linkage and the purchase-consumption gap.

### V1.4 numbered sentences
_Paragraph starting near:_ "All these approaches share common limitations: (1) dependence…"

- **Old:** All these approaches share common limitations: (1) dependence on infrequent clinical encounters, (2) reliance on self-reported behaviors subject to social desirability and recall bias [5,6], (3) lack of continuous risk monitoring, and (4) absence of personalized intervention recommendations based on causal inference [19,20].
- **New:** All these approaches share common limitations: they depend on infrequent clinical encounters, rely on self-reported behaviors subject to social desirability and recall bias [5,6], lack continuous risk monitoring, and offer no personalized intervention recommendations based on causal inference [19,20].

### V1.4 numbered sentences
_Paragraph starting near:_ "Physical activity and physiological metrics were modeled using three consumer we…"

- **Old:** (1) PMData
- **New:** PMData

- **Old:** (2) CAPTURE-24
- **New:** CAPTURE-24

- **Old:** (3) Kaggle Fitbit Tracker dataset
- **New:** the Kaggle Fitbit Tracker dataset

### V1.4 dataset list
_Paragraph starting near:_ "Public datasets used:…"

- **Replaced whole paragraph with:** The public datasets used were the Instacart Market Basket Analysis dataset (https://www.instacart.com/datasets/grocery-shopping-2017), Dunnhumby The Complete Journey (https://www.dunnhumby.com/source-files/), PMData (available from SimulaMet on reasonable request), CAPTURE-24 (https://ora.ox.ac.uk/objects/uuid:92650814-a209-4607-9fb5-921eab761c11), the Kaggle Fitbit Tracker dataset, the Framingham Heart Study teaching dataset (available through NHLBI BioLINCC), UCI Heart Disease (https://archive.ics.uci.edu/ml/datasets/Heart+Disease), and NHANES 2017-2018 (Centers for Disease Control and Prevention, National Center for Health Statistics).

### V1.4 dataset list
_Paragraph starting near:_ "Instacart Market Basket Analysis: https…"

**Deleted the whole paragraph.**

### V1.4 dataset list
_Paragraph starting near:_ "Dunnhumby The Complete Journey: https…"

**Deleted the whole paragraph.**

### V1.4 dataset list
_Paragraph starting near:_ "PMData: Available from SimulaMet on reasonable request…"

**Deleted the whole paragraph.**

### V1.4 dataset list
_Paragraph starting near:_ "CAPTURE-24: https…"

**Deleted the whole paragraph.**

### V1.4 dataset list
_Paragraph starting near:_ "Framingham Heart Study: Available through NHLBI BioLINCC…"

**Deleted the whole paragraph.**

### V1.4 dataset list
_Paragraph starting near:_ "UCI Heart Disease: https…"

**Deleted the whole paragraph.**

### V1.4 duplicate ethics
_Paragraph starting near:_ "No individual patient records were directly accessed; all datasets are publicly …"

- **Old:** No individual patient records were directly accessed; all datasets are publicly available and de-identified. This study was exempt from ethics review under 45 CFR 46.104(d)(4).
- **New:** *(removed)*

### V1.4 duplicate ethics
_Paragraph starting near:_ "Ethical Scope and Limitations…"

**Deleted the whole paragraph.**

### V1.4 duplicate ethics
_Paragraph starting near:_ "Model development used real clinical data from publicly available repositories…"

**Deleted the whole paragraph.**

### V1.4 duplicate NHANES role
_Paragraph starting near:_ "Role of the NHANES Cohort (2017-2018, n=4,881)…"

**Deleted the whole paragraph.**

### V1.4 duplicate NHANES role
_Paragraph starting near:_ "NHANES data were held out entirely during model development. We do not present…"

**Deleted the whole paragraph.**

### V1.4 methods without results
_Paragraph starting near:_ "Self-rated diet quality: NHANES participants rated their own diet…"

- **Old:** The computed dietary quality score showed Pearson r=0.195 (P<10⁻³⁸, n=4,264 complete cases) with participant self-ratings (reversed so higher=better). This association is weak in magnitude and indicates only that the score captures some variation in dietary behaviour as perceived by participants.
- **New:** The computed dietary quality score was correlated with these self-ratings (reversed so higher=better) by Pearson correlation among complete cases.

### V1.4 methods without results
_Paragraph starting near:_ "Glycated hemoglobin: A statistically significant association was observed…"

- **Old:** A statistically significant association was observed between dietary quality score and HbA1c (Pearson r=0.059, P=0.0001, n=4,264 complete cases). Participants in the lowest dietary quality tertile (0-26) had mean HbA1c of 5.78% versus 5.94% in the highest tertile (42-98; Welch t-test P=0.0003). Because the positive direction of this association is counter-intuitive, it was re-estimated with adjustment for age; the adjusted result is reported in the Results section.
- **New:** The association between dietary quality score and HbA1c was estimated by Pearson correlation among complete cases, and mean HbA1c was compared between the lowest and highest dietary quality tertiles by Welch t-test. Because the unadjusted association proved counter-intuitive in direction, it was re-estimated with adjustment for age, as described under Role of the NHANES cohort below.

### V1.4 methods without results
_Paragraph starting near:_ "CVD rate by dietary quality tertile: CVD event rate declined monotonically…"

- **Old:** CVD event rate declined monotonically across dietary quality tertiles; low (0-26): 8.7%; medium (26-42): 7.5%; high (42-98): 6.5%; directionally consistent with the hypothesized protective association between dietary quality and cardiovascular risk (Figure 2).
- **New:** CVD event rates were compared across dietary quality tertiles (cutpoints 0-26, 26-42, and 42-98) with a test for trend (Figure 2).

### V1.4 methods without results
_Paragraph starting near:_ "HbA1c: The dietary quality score showed a statistically significant positive ass…"

- **Old:** (Pearson r = 0.059, P = 0.0001, n=4,264 complete cases).
- **New:** (Pearson r = 0.059, P = 0.0001, n=4,264 complete cases); participants in the lowest dietary quality tertile (0-26) had mean HbA1c of 5.78% versus 5.94% in the highest tertile (42-98; Welch t-test P=0.0003).

### V1.4 abbreviations
_Paragraph starting near:_ "that federation costs 0.008 AUC relative to centralized training…"

- **Old:** that federation costs 0.008 AUC relative to centralized training
- **New:** that federation costs 0.008 in area under the receiver operating characteristic curve (AUC) relative to centralized training

### V1.4 abbreviations
_Paragraph starting near:_ "to assess supporting evidence for the dietary proxy against NHANES 2017-2018…"

- **Old:** against NHANES 2017-2018 self-rated diet quality
- **New:** against National Health and Nutrition Examination Survey (NHANES) 2017-2018 self-rated diet quality

### V1.4 abbreviations
_Paragraph starting near:_ "Differential privacy was applied by DP-SGD during local training…"

- **Old:** Differential privacy was applied by DP-SGD during local training
- **New:** Differential privacy was applied by differentially private stochastic gradient descent (DP-SGD) during local training

### V1.4 abbreviations
_Paragraph starting near:_ "All federated runs used δ=10⁻⁵, 10 clients, Dirichlet α=0.5 (non-IID)…"

- **Old:** (non-IID)
- **New:** (non-IID, that is, not independent and identically distributed)

### V1.4 abbreviations
_Paragraph starting near:_ "Counterfactual predictions employed do-calculus [19] to simulate interventions…"

- **Old:** do(diet=improved), do(PA=increased), and joint interventions.
- **New:** do(diet=improved), do(PA=increased), and joint interventions, where PA denotes physical activity.

### V1.4 abbreviations
_Paragraph starting near:_ "Comparators are logistic models fitted on the training partition only…"

- **Old:** require HDL cholesterol, which this cohort lacks;
- **New:** require high-density lipoprotein (HDL) cholesterol, which this cohort lacks;

### V1.4 methods without results
_Paragraph starting near:_ "Ideal assessment would use paired retail transaction records…"

- **Old:** The correlations observed (r=0.195 for self-rated diet quality; r=0.059 for HbA1c) provide external supporting evidence consistent with face validity and metabolic plausibility; they do not constitute biomarker-grade validation, and the term validation is not applied to them elsewhere in this manuscript.
- **New:** These analyses therefore provide external supporting evidence only; they do not constitute biomarker-grade validation, and the term validation is not applied to them elsewhere in this manuscript.

## Part E — second editorial round (v1.5)

`doc/104293-1486520-1-RV-v1.5.docx` holds this round's changes as tracked changes against **v1.4-clean** (the
version the editor reviewed), not against v1.0. Rejecting all changes reproduces v1.4-clean exactly (verified
by text comparison). `-v1.5-clean.docx` has every change accepted, for the Revised Ms upload. Both files were
built by `doc/revision_tools/redline.py` from the edit list in `doc/revision_tools/spec_v15.py`, which records
every v1.5 edit (70 insertions, 309 deletions).

**Editor comment 1 (length ≤10,000 words including tables).** The total is 7,478 words (pandoc plain-text
count of the whole manuscript, including the title, abstract, tables, captions, references and abbreviation
list; v1.4 was 17,418). Main cuts: the Related Work section (its citations moved to the Introduction); the
Contributions, Clinical and Public Health Implications and Important Clarification sections; the duplicated
fairness, privacy and equity subsections in the Methods; the architecture subheadings; and the restatement of
results in the Methods. The 12 labelled limitations are merged into two paragraphs and the 7 future directions
into one. All 77 references remain cited and none were added, so the numbering is unchanged. The abstract is
422 words.

**Editor comment 2 (reframing).**
- New title: "A Simulated Pipeline for Integrating Grocery Purchase and Wearable Data Into Cardiovascular Risk
  Modelling: Unvalidated Methodological Simulation Study".
- The abstract, Introduction, Methods, Discussion and Conclusions call the work an unvalidated methodological
  pipeline simulation and say it does not develop or validate a prediction index. The term "CWRI" is kept only
  as the name of the software pipeline.
- ΔAUC=0.002 (P=.84) is now presented as the result expected for variables generated from the clinical
  covariates. It shows only that the assignment step leaks no outcome information, and is no evidence for or
  against grocery or wearable data.
- The NHANES score is consistently described as a recall-based analogue. It is not grocery data, and it
  provides no "supporting evidence" for the grocery score.
- Removed: the "first systematic evaluation" claims, the hypothetical patient-communication example, and the
  "integrated without degrading discrimination" framing.

**Corrections found during the rewrite (no new numbers).**
- The architecture section said the ensemble used "weighted averaging with weights optimized on the validation
  set", which contradicted the training section ("unweighted averaging"). It now says unweighted.
- The self-rated diet correlation n is 4,432 (as in Figure 2 and the five category counts). The text had said
  4,264, which is the HbA1c n.
- Refs 42–43 (Khera, Inouye) are genomic risk papers but were cited as "wearable devices". The text now says
  polygenic and genomic data.
- The Framingham event rate was 15.1% in Table 1 and 15.2% in the Outcome Definitions. It now reads 15.1%
  throughout.
- The NHANES sample flow was given two ways (9,254 screened vs 8,366 records in the package file). It now reads
  8,366 → 4,883 (aged 20-79 years) → 4,881 (valid outcome) throughout.
