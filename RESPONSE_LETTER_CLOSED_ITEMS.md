# Response-letter text — items closed with verified numbers

Plain text, ready to paste into the JMIR "Author Response to Comments" field (which strips
formatting). Each block replaces the corresponding placeholder in the earlier draft letter.

Every item is now drafted. The three that were previously blocked by the missing pipeline (M3, m5,
and the Framingham training configuration under M2) have been resolved: the Framingham cohort was
recovered from a public source, the assignment procedure and the membership-inference attack were
reimplemented, and every analysis was re-run. All numbers below were produced by scripts in the
public repository and supersede those in the original submission.

The most important disclosure is the first section. It should be read before the others, because
it changes the paper's principal result.

---

## PRIMARY DISCRIMINATION ESTIMATE — unprompted disclosure, please read first

> In preparing this revision we recovered the Framingham cohort, re-ran the primary analysis, and
> must report that the discrimination estimate in the original submission is not reproducible. We
> are correcting it rather than defending it.
>
> The Framingham teaching dataset is publicly available and we have added its retrieval to the
> repository. Requiring non-missing total cholesterol and heart rate recovers the cohort of 4,189
> participants reported in the original submission exactly. Retraining the same ensemble on that
> cohort, with the partitions and hyperparameters now stated in the Methods, gives an AUC of 0.703
> (95% CI 0.654 to 0.752) on the held-out partition and 0.700 (0.679 to 0.721) out-of-fold across
> the whole cohort. The originally reported value was 0.863 (0.851 to 0.875). The difference is
> approximately 0.16 AUC and the original value falls far outside the interval obtained under every
> protocol we tried, including five independent stratified splits, which ranged from 0.660 to 0.702.
>
> Two further results follow from the same re-analysis and we report them because they bear on the
> paper's claims. First, logistic regression on the same variables reaches 0.727 (0.706 to 0.748)
> and a logistic model on office-based traditional risk factors alone reaches 0.710 (0.661 to
> 0.760); the ensemble does not outperform either, and no pairwise difference is statistically
> significant. Second, the ensemble does not outperform its own best component: FT-Transformer
> alone reaches 0.706. The ordering of the three base architectures is the reverse of that reported
> in the original submission.
>
> We could not reproduce the SCORE2 and Framingham Risk Score comparisons at all. Both scores
> require high-density lipoprotein cholesterol, which the Framingham teaching dataset does not
> contain, as does QRISK3. Table 2 now reports comparators that are computable on this cohort and
> says plainly that the published scores are not.
>
> We recognise that this materially changes the paper. The claim of improved prediction beyond
> established clinical scores has been withdrawn from the Abstract, Results, Discussion and
> Conclusion. The manuscript is now presented as a methodological proof-of-concept whose principal
> empirical finding is a null one.

---

## EDITORIAL COMMENT 4 — construct validity / ablation

Replaces the `[AUTHORS: this analysis needs to be run...]` marker.

> We have run the ablation, and we have changed where it is run, for a reason we want to state
> plainly. An ablation confined to the UCI or Framingham cohorts cannot answer the question the
> reviewer is asking. Because the dietary and wearable variables in those cohorts were assigned
> from population-level distributions conditional on participant characteristics, any increment
> they produced would reflect the conditioning variables rather than participant-specific dietary
> or activity information; a null result would be uninformative and a positive result would
> indicate leakage rather than signal. We therefore performed the ablation in the one cohort in
> which the dietary quality score is an observed individual-level measurement, NHANES 2017-2018,
> where the score is computed from each participant's own 24-hour dietary recall.
>
> Among the 3,777 NHANES participants with complete clinical, dietary, and outcome data (274
> events, 7.25%), a model restricted to observed clinical variables achieved an AUC of 0.750 (95%
> CI 0.695 to 0.803). Adding the observed dietary quality score gave an AUC of 0.755 (95% CI 0.700
> to 0.811), an absolute increment of 0.006 that was not statistically significant (DeLong z=0.43,
> P=.66). Because the held-out partition contains only 55 events, we repeated the comparison
> across five stratified splits with all other settings unchanged: the mean increment was 0.002
> (SD 0.014), it ranged from -0.018 to +0.023, no split reached significance (all P>.23), and the
> direction of the increment was not consistent across splits.
>
> We have since been able to test the assigned variables directly rather than argue from the
> observed ones. Adding the assigned dietary quality score, the four assigned wearable metrics and
> the assigned diet-by-activity interaction term to the observed clinical set in the Framingham
> cohort changed the held-out AUC from 0.696 to 0.698, an increment of 0.002 that was not
> significant (DeLong z=0.20, P=.84). The two tests therefore agree: 0.006 (P=.66) when the dietary
> score is observed, 0.002 (P=.84) when it is assigned.
>
> We regard this as the conservative form of the test the reviewer requested. The NHANES dietary
> score is observed rather than assigned, so it is the most favourable case for the modality, and
> the Framingham arm confirms directly what we had previously only been able to infer. The conclusion we draw, and now state in the manuscript, is that discrimination is
> carried by the observed clinical variables and that dietary information of this kind adds no
> detectable predictive value beyond them. This precludes any claim of incremental predictive
> value for the retail transaction modality, which we have removed.
>
> Two deviations from the pre-specified feature list were unavoidable and are stated in the
> Methods. NHANES 2017-2018 as distributed contains no low-density lipoprotein cholesterol, so
> high-density lipoprotein cholesterol was used in its place; and it contains no accelerometry, so
> no wearable arm and no diet-by-activity interaction term could be constructed. The ablation
> therefore does not extend to the wearable modality, and we say so.

---

## REVIEWER DS — MAJOR COMMENT 2 (partitions, heterogeneity, feature importance)

> We have addressed each part of this comment.
>
> On the handling of outcome heterogeneity, the combined UCI plus Framingham development cohort no
> longer exists; each cohort is modelled against its own outcome and reported separately, as set
> out in our response to editorial comment 5. Heterogeneity is therefore handled by not pooling.
>
> On partitions, the manuscript now states them explicitly and Figure 1 has been redrawn to show
> them. For the NHANES analyses the complete-case cohort of 3,777 participants was partitioned by
> stratified sampling into a training set of 2,416, a validation set of 605 used solely for early
> stopping, and a held-out test partition of 756 that informed no training or model-selection
> decision at any stage. For the subgroup and calibration analyses, out-of-fold predictions were
> generated by stratified five-fold cross-validation over the same cohort, so that every
> participant contributed exactly one out-of-sample prediction.
>
> We are now able to answer part (a), which we could not answer at the time of our earlier
> correspondence. The Framingham cohort of 4,189 participants contains 4,171 with complete data on
> the modelled variables. These were partitioned by stratified sampling into a training set of
> 2,668, a validation set of 668 used solely for early stopping, and a held-out test partition of
> 835, containing 399, 100 and 125 events respectively, with seed 42. Feature scaling was fitted on
> the training partition alone. The UCI cohort is partitioned independently and is not used for the
> ten-year model.
>
> We must also correct the training configuration carried over from the original submission, which
> did not match the implementation on any of four counts. There was no hyperparameter search and no
> nested cross-validation. Training used AdamW rather than Adam, with a learning rate of 1e-3 and
> weight decay of 1e-5, batch size 256, dropout 0.3, at most 100 epochs, the learning rate halved
> after five epochs without improvement, early stopping on validation loss rather than validation
> AUC with a patience of 10 epochs, and an unweighted binary cross-entropy objective rather than a
> class-weighted one. Class imbalance was not reweighted. The Methods now state this, and it is
> verifiable against src/models/deep_learning.py in the repository.
>
> We also noticed, in re-checking this comment, that the manuscript promised a separate UCI result
> and never gave one. It does now. Among the 918 UCI participants across the four sites (507 with
> prevalent angiographic disease, 55.2%), a model on the observed clinical variables reached an AUC
> of 0.892 (95% CI 0.843 to 0.935) on the held-out partition and 0.865 (0.841 to 0.888) out-of-fold;
> logistic regression reached 0.909 and 0.873 respectively, the difference not significant (DeLong
> P=.12). Discrimination is much higher than in Framingham, which we are careful to say is not
> evidence of a better model: the UCI outcome is prevalent disease ascertained at catheterisation
> in a referred population, the Framingham outcome incident disease over ten years. We report no
> pooled estimate, and no assigned variable enters the UCI analysis.
>
> On feature importance, we have added the qualification the reviewer's third point calls for.
> Feature importances estimated against different outcome constructs are not directly comparable,
> and no single ranking pooled across cohorts is reported. We have also added a statement that
> importances attaching to variables that were assigned rather than observed reflect the
> conditioning variables used in the assignment procedure and cannot be read as evidence of a
> physiological relationship. This qualification matters for our own reported ranking, in which two
> of the five highest-ranked predictors are assigned variables, and we now say so directly rather
> than leave it implied.

---

## REVIEWER DS — MAJOR COMMENT 3 (step-by-step feature derivation and mapping)

Previously blocked. Now answered, including a disclosure we would rather not have to make.

> The reviewer asks for a step-by-step account of how the retail-derived and wearable-derived
> variables were generated and mapped to participants in C1 and C2, and for a statement of which
> model inputs are observed and which are not. We answer (a), (b) and (d) directly. On (c) we must
> report a failure of provenance.
>
> On (c): the code that performed the assignment for the original submission could not be
> recovered, and we are therefore unable to state the conditioning variables, the sampling method,
> or the random seed that produced the originally reported results. We considered it unacceptable
> to leave the Methods asserting a procedure we could not exhibit. For this revision the procedure
> has been reimplemented from the description in the Methods and is reported in its place, and it
> is in the repository the reviewer indicated they would check, as scripts/run_framingham_
> assignment.py. In the reimplementation a standardised health-risk index is formed from age, body
> mass index, systolic blood pressure, smoking status, diabetes status and sex; each assigned
> variable is then drawn from a distribution whose location is a fixed multiple of that index,
> signed according to the variable's expected direction of association with cardiovascular risk,
> with residual noise scaled so that the target marginal mean and standard deviation are preserved.
> The random seed is 42. The cardiovascular outcome is not among the conditioning variables. We
> state plainly that this is a reimplementation and that the results it produces are not the results
> originally reported.
>
> On (d), which we think is the most consequential part of the reviewer's question, the distinction
> is now given explicitly in the Methods and drawn in Figure 1. Observed individual-level
> measurements are age, sex, body mass index, systolic and diastolic blood pressure, total
> cholesterol, diabetes status, smoking status and the cardiovascular outcome. Assigned from
> population-level distributions are the dietary quality score, resting heart rate, daily step
> count, moderate-to-vigorous physical activity minutes, sedentary hours and the diet-by-activity
> interaction term. We also correct an error here: the original submission listed low-density
> lipoprotein cholesterol among the observed clinical variables, but neither clinical cohort
> contains it, and no LDL term enters any model. High-density lipoprotein cholesterol is observed
> in NHANES only.
>
> We note that the reimplemented assignment adds 0.002 AUC (DeLong P=.84), reported under editorial
> comment 4. We regard that null as the result the design requires: an assignment procedure that
> conditioned on the outcome would instead have produced a large and spurious increment, and the
> sensitivity analysis in Table 3 shows what that failure mode looks like.

---

## REVIEWER DS — MAJOR COMMENT 4 (adjustment set, confounders vs mediators, total vs direct effects)

> The reviewer asks us to justify the adjustment set used for each causal analysis and to clarify
> whether the estimates are total or direct effects. Checking the specification against the data
> revealed that it could not be executed as written, and we report that rather than restate it.
>
> Three problems arise. First, the adjustment set is not constructible in the cohorts it was said
> to have been applied to. It specified age, sex, race and ethnicity, educational attainment,
> household income and smoking status; race and ethnicity and household income are absent from both
> the UCI and Framingham cohorts, and educational attainment and smoking status are absent from
> UCI, leaving only age and sex available in both. Second, a hazard ratio is not estimable on the
> Framingham teaching dataset, which records a binary ten-year indicator and no event times; only a
> risk ratio or odds ratio is defined, so the hazard ratios previously reported cannot have come
> from this cohort.
>
> Third, and this bears directly on the reviewer's own observation that variables may act as
> confounders or mediators depending on the assumed graph, the apparent protective association is
> an artifact of the mediator designation. Contrasting the 25th and 75th percentiles of the
> assigned dietary quality score under the stated adjustment set gives a risk ratio of 0.882 (95%
> CI 0.791 to 0.982). Additionally adjusting for body mass index, systolic blood pressure and
> diabetes gives 1.000 (0.898 to 1.114). Those three variables are precisely the ones the
> assignment procedure conditioned on, and the Methods designate them as mediators and therefore
> leave them unadjusted. The association is the conditioning variables re-expressed.
>
> We have accordingly withdrawn Table 3's causal effect estimates and replaced the table with this
> sensitivity analysis, which we believe is the more informative result and which answers the
> reviewer's question directly. We have also withdrawn the counterfactual risk-difference figure
> and the E-value interpretation, noting that an E-value addresses unmeasured confounding whereas
> the confounding identified here is measured, so no E-value can speak to it.

---

## REVIEWER DS — MINOR COMMENT 1 (loyalty-card literature)

> We have narrowed the novelty claim and added a review of the prior literature, with citations.
> The claim now asserts only the absence of prior work evaluating retail transaction data as an
> automated dietary proxy specifically for cardiovascular risk prediction, rather than the absence
> of prior work on transaction data and health generally. The added paragraph cites two recent
> reviews mapping the use of supermarket loyalty card data across health research and dietary
> intervention evaluation; work deriving dietary patterns and nutrient profiles directly from
> supermarket transaction records; the STRIDE study validating purchase-derived dietary measures
> against self-reported intake; a systematic review of supermarket electronic sales data for
> population dietary surveillance; and a supermarket-based intervention trial with cardiometabolic
> outcomes. We note that the STRIDE validation is directly relevant to our own inferential step,
> and we have cited it as such.

---

## REVIEWER DS — MINOR COMMENT 4 (age-adjusted HbA1c)

Replaces the `[AUTHORS: this analysis needs to be run before the letter is sent...]` marker.

> We agree, and we have added the age-adjusted analysis. On the 4,264 participants with complete
> dietary, glycated hemoglobin, and age data, the counter-intuitive positive association attenuates
> from r=0.059 (P<.001) to a partial correlation of r=0.021 (P=.18) after adjustment for age. The
> corresponding linear model coefficient falls from 0.0037 (95% CI 0.0018 to 0.0056) to 0.0012 (95%
> CI -0.0006 to 0.0030). Age is associated with both the dietary quality score (r=0.125) and
> glycated hemoglobin (r=0.318). The age-confounding explanation given in the text is therefore
> supported, and we have added a statement that the unadjusted positive association should not be
> interpreted as evidence of a diet-glycemia relationship.
>
> For completeness we also report a model additionally adjusted for sex and body mass index, in
> which the coefficient is 0.0029 (95% CI 0.0011 to 0.0046; P=.002). Because body mass index
> plausibly lies downstream of diet, we regard the age-adjusted estimate as the appropriate primary
> comparison and say so in the text.
>
> While preparing this analysis we identified and corrected four errors in the reported NHANES
> figures: the number of complete cases was 4,264 rather than 4,243; the event split was 322 and
> 3,942 rather than 319 and 3,924; the mean glycated hemoglobin in the highest dietary quality
> tertile was 5.94% rather than 5.85%; and the tertile boundaries were 0-26, 26-42, and 42-98
> rather than 0-23, 23-49, and 49-100. The correlation coefficients and the tertile event rates
> were correct as reported.

---

## REVIEWER DS — MINOR COMMENT 5 (MIA implementation, Dirichlet alpha, client count)

Previously blocked. The experiments have now been implemented and run.

> The reviewer asks for the membership-inference implementation, the rationale for a Dirichlet
> concentration of 0.5, and the rationale for ten clients. Answering required us to establish first
> that two of these were not in the repository at all, and we report the consequences.
>
> Dirichlet partitioning was not implemented. The code partitioned clients by label-sorted shards.
> We have added Dirichlet partitioning, following Hsu et al., and it is what we now report. There
> was likewise no membership-inference implementation; we have added a confidence-threshold attack
> following Shokri et al., evaluated on 7,500 training members and 7,500 held-out non-members, with
> the threshold chosen to maximise balanced accuracy, so the figure reported is the strongest attack
> of this form rather than a typical one. Differential privacy uses DP-SGD with Renyi accounting.
>
> The privacy budget is where our correction is largest. Privacy must be accounted over the whole
> composition, that is over every client and every communication round, not per round. Composed over
> 50 rounds and 10 clients, the noise levels we examined consume total budgets between epsilon 37.8
> and epsilon 2,079, at which discrimination is essentially unchanged. Reaching the stated budget of
> epsilon 1.0 is possible, but it requires a noise multiplier of 171, and at that setting the model
> retains no discriminative ability whatever, with an AUC of 0.504. At epsilon 5.0 the AUC is 0.520.
> We therefore withdraw the claim that epsilon 1.0 is attainable at negligible cost; on these
> experiments it is not, and Table 4 now reports the trade-off as measured.
>
> The membership-inference result requires a similar correction. The attack achieves 50.8% balanced
> accuracy against the private model, close to the 50% random baseline, which on its own would
> support the original claim. But it achieves 50.9% against the centralized model, which the
> original submission reported as 67.3%. There is therefore no privacy gap for the mechanism to
> close. The honest conclusion, which the manuscript now states, is that these experiments
> demonstrate no measurable privacy risk and correspondingly no measurable privacy benefit, rather
> than that the mechanism was shown to work. We believe the most likely explanation is that a model
> with this little discrimination does not memorise its training set.
>
> On the configuration rationale the reviewer asks for: a concentration of 0.5 is the conventional
> moderate-heterogeneity setting, and ten clients with roughly 3,000 samples each approximates a
> multi-hospital consortium while keeping per-client samples adequate for stable local training. We
> have not performed a sensitivity analysis across alternative concentrations or client counts, and
> the manuscript now says so rather than implying such a sweep was done.
>
> Federation itself remains close to cost-free: the federated model reaches 0.601 against 0.609 for
> centralized training on the same synthetic cohort, and client dropout of 10% and 20% produces no
> material degradation. These figures are lower in absolute terms than those originally reported
> because the synthetic cohort supports little discrimination; the comparison that matters here is
> the difference between federated and centralized training, not the level.

---

## REVIEWER DS — MINOR COMMENT 6 (Cochran's Q derivation)

Replaces the `[AUTHORS TO CONFIRM: report the Q value, degrees of freedom, and P value...]` marker.

> We have added the methodological detail and the statistics themselves. Subgroup analyses use
> out-of-fold predictions from stratified five-fold cross-validation over the NHANES complete-case
> cohort, so that each subgroup retains enough events to support an estimate. Subgroup-specific
> AUCs and their standard errors were obtained by bootstrap resampling within each subgroup (1,000
> iterations). Each subgroup was weighted by the inverse of its squared standard error, a pooled
> weighted mean AUC was computed, and Q was calculated as the weighted sum of squared deviations of
> the subgroup AUCs from that pooled mean, referred to a chi-square distribution with degrees of
> freedom equal to the number of subgroups minus one. Subgroups with fewer than 10 events or 10
> non-events were not estimated.
>
> Overall out-of-fold discrimination was AUC 0.779 across 3,777 participants and 274 events.
> Discrimination did not differ significantly across age strata (Q=1.73, df=2, P=.42), between
> males and females (Q=0.22, df=1, P=.64), or across strata of predicted risk (Q=0.48, df=3,
> P=.92). It was lower among current smokers than among those not currently smoking, at borderline
> significance (Q=3.02, df=1, P=.08).
>
> One subgroup result is significant and we report it prominently rather than in passing:
> discrimination was significantly lower among participants with physician-diagnosed diabetes
> (AUC 0.648) than among those without (0.764; Q=12.10, df=1, P=.001). The model therefore
> discriminates materially less well in the subgroup at highest baseline risk. We have added this
> to the Limitations as a property of the present model.
>
> We note also that the subgroup table in the previous version reported figures we were unable to
> reproduce, and it has been rebuilt from the analysis described above.

---

## Additional corrections we are disclosing unprompted

Suggested placement: a short paragraph at the end of the letter.

> In preparing this revision we re-verified every quantitative claim in the manuscript against our
> analysis code, and where code did not exist we wrote it and re-ran the analysis. Beyond the
> changes described above, this identified a number of discrepancies that we are correcting and
> disclosing without prompting.
>
> On model behaviour: the calibration statistics previously reported were not reproducible, and the
> model is in fact significantly miscalibrated, over-predicting at the upper end of the risk
> distribution (Hosmer-Lemeshow chi-square=67.3, df=8, P<.001; calibration slope 0.731). We now
> report this as a limitation, together with the finding that discrimination is significantly lower
> among participants with diagnosed diabetes (AUC 0.648 versus 0.764; Cochran Q=12.10, df=1,
> P=.001), which is to say in the subgroup at highest baseline risk.
>
> On interpretability: the SHAP ranking previously reported could not be reproduced and included
> low-density lipoprotein cholesterol, a variable absent from every cohort in the study. Recomputed
> on the fitted model, the ranking is led by age, sex, systolic blood pressure, current smoking and
> total cholesterol; observed clinical variables account for 80% of total importance and assigned
> variables for 20%, and no assigned variable appears among the five highest-ranked. We have also
> withdrawn the reported correlation between TabNet attention weights and SHAP values, because the
> attention mechanism in the implementation is a single-head gate over the input features rather
> than a TabNet decision-step mask, so the quantity described was not the quantity computed.
>
> On reporting accuracy: the participant flow for NHANES did not correspond to the data source
> cited; the stated software versions did not match the environment used; the stated architecture
> hyperparameters did not match the implementation; the synthetic cohort was described as generated
> by copula-based simulation, whereas the generator conditions on a latent health index and no
> copula code exists; and several Table 1 descriptives for the Framingham cohort had been computed
> before rather than after the cohort filter was applied. We have corrected each of these. We have
> also corrected a claim in the Discussion that the ensemble outperformed its individual
> architectures, which the re-analysis shows it does not.
>
> Finally, we have fixed two defects in the public repository: one that prevented the TabNet
> component from executing at all, and one in the data-loading path that silently substituted
> synthetic data for the Framingham cohort when the file was absent, which we consider the more
> serious of the two.

---

## Nothing remains blocked

Every item raised by the editors and by Reviewer DS is now answered with numbers produced by code
in the public repository. The three items that were blocked in our earlier draft — the assignment
procedure under E4 and M3, the Framingham training configuration under M2, and the federated and
membership-inference specifics under m5 — were resolved by recovering the Framingham cohort from a
public source and reimplementing the missing components. In each case we have said explicitly where
a reimplementation stands in place of code that could not be recovered.

---

## Additional analyses — model tuning, class imbalance, recalibration, diabetes subgroup

Suggested placement: after the unprompted-corrections paragraph.

> Having reported that the model was significantly miscalibrated and was trained with fixed default
> hyperparameters, we added four analyses to address these weaknesses directly. All are in the
> public repository (scripts/run_framingham_tuned.py, run_framingham_imbalance.py,
> run_nhanes_recalibration.py, run_nhanes_diabetes.py).
>
> First, each base architecture was tuned by random search scored by inner cross-validation on
> development data only, nested within each outer fold for the out-of-fold estimate, and logistic
> regression was given the same search so that tuned models are compared with tuned models. Tuning
> raised the ensemble's out-of-fold AUC from 0.703 to 0.711 (P=.09) and TabNet's from 0.640 to 0.663
> (P=.02); the tuned FT-Transformer alone reached 0.726, matching tuned logistic regression (0.727;
> P=.74). Second, a class-weighted loss raised the tuned ensemble to 0.718 (95% CI 0.697 to 0.739;
> P=.02 versus unweighted), no longer significantly below logistic regression (P=.07). Third, cross-
> fitted logistic recalibration restored calibration: in Framingham the slope became 0.99 and the
> Hosmer-Lemeshow test was no longer significant (P=.77); in NHANES the slope moved from 0.729 to
> 0.987 and top-decile predicted risk from 40.0% to 25.8% against 22.0% observed, although the
> Hosmer-Lemeshow test remained significant (P=.008). Fourth, we tested two pre-specified remedies
> for the lower discrimination among participants with diabetes, adding glycated hemoglobin and adding
> diabetes interaction terms; neither narrowed the gap, and both together made it worse (0.614;
> P=.03). We report this as a remaining limitation.
>
> We also corrected an inconsistency: the held-out estimate in Table 2 uses the 4,119 participants
> with complete office-model variables, while the other Framingham analyses use the 4,171 with complete
> clinical variables. Both partitions are now stated in the Methods.
