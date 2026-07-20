# Annotated Bibliography: 17 Verified Peer-Reviewed Sources for a Bachelor's Thesis on Machine Learning for Survey Response Prediction in Online Panels

## TL;DR
- All 17 requested source slots are filled with real, peer-reviewed publications (or recognised standard monographs), each verified against original publisher records; full bibliographic details, DOIs/URLs, and 1–2 sentence relevance descriptions are given below.
- Canonical references exist for every methods item in the brief: Bergmeir & Benítez (2012) for sliding-window CV, Ojala & Garriga (2010) for permutation classifier tests, Demšar (2006) for paired Wilcoxon, Niculescu-Mizil & Caruana (2005) and Platt (1999) for calibration, Davis & Goadrich (2006) / Saito & Rehmsmeier (2015) for AUC-PR, Strobl et al. (2007) for MDI bias, Brier (1950), Järvelin & Kekäläinen (2002) for NDCG, He & Garcia (2009) / Japkowicz & Stephen (2002) for imbalance, and Reimers & Gurevych (2019) for SBERT.
- Two minor ambiguities were resolved: (i) "Fisher 1932" should be cited as Fisher's monograph *Statistical Methods for Research Workers* (1st ed. 1925, 4th ed. 1932, Oliver & Boyd), where the combined-probability method appears in §21.1; (ii) for lift/gain charts the strongest peer-reviewed primary reference is Vuk & Curk (2006), with Provost & Fawcett (2013) as a widely accepted textbook fallback.

## Key Findings
- **Statistical evaluation methods (Methods 5.x)**: Bergmeir & Benítez (2012), Ojala & Garriga (2010), Demšar (2006), Fisher (1925/1932), Niculescu-Mizil & Caruana (2005), Platt (1999), Davis & Goadrich (2006), Saito & Rehmsmeier (2015), Brier (1950), Järvelin & Kekäläinen (2002), Efron & Tibshirani (1993), Vuk & Curk (2006).
- **Model-internal methods (Methods 5.x)**: McLachlan & Peel (2000) and Reynolds (2009) for GMM + BIC; Strobl et al. (2007) for MDI/Gini bias; He & Garcia (2009) and Japkowicz & Stephen (2002) for class imbalance; Reimers & Gurevych (2019) for SBERT.
- **Survey-methodology background (Related Work 2.1–2.4, Discussion 6.5)**: Couper (2000), Bethlehem (2010), Lugtig (2014), Kreuter et al. (2010).

## Details

### Methods 5.x — Validation, significance testing, and metrics

**1. Sliding-window / walk-forward temporal cross-validation (Methods 5.x — Evaluation protocol)**
- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192–213. https://doi.org/10.1016/j.ins.2011.12.028
- Establishes that standard random/k-fold cross-validation violates temporal-dependence assumptions and empirically compares forward-chaining (walk-forward / blocked) CV against last-block out-of-sample evaluation; the canonical justification for using sliding-window / time-ordered CV in ML applied to sequential or panel data.

**2. Permutation significance tests for classifiers (Methods 5.x — Significance testing of model vs. chance)**
- Ojala, M., & Garriga, G. C. (2010). Permutation Tests for Studying Classifier Performance. *Journal of Machine Learning Research*, 11, 1833–1863. http://www.jmlr.org/papers/v11/ojala10a.html
- Develops both the label-permutation null distribution (does the classifier exploit any real feature–label relationship?) and the within-class feature-permutation test (does it exploit feature interdependence?), with explicit small-sample p-value computation; the standard reference for permutation-based significance assessment of ML classifiers.

**3. Fisher's combined probability test (Methods 5.x — Aggregating per-fold p-values)**
- Fisher, R. A. (1925). *Statistical Methods for Research Workers*. Edinburgh & London: Oliver & Boyd. (Combined-probability statistic introduced in §21.1; later editions, including the 4th edition of 1932, are the canonical "Fisher 1932" citation; the 4th edition has pp. xiv + 307.)
- Introduces the statistic −2 Σ ln(p_i), which under independence and the null follows χ²(2k) and aggregates k independent p-values into a single joint test; the original reference for combining per-fold permutation-test p-values across CV folds into one overall significance statement.

**4. Wilcoxon signed-rank test for paired model comparison (Methods 5.x — Per-fold paired comparison of two models)**
- Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. *Journal of Machine Learning Research*, 7, 1–30. https://www.jmlr.org/papers/v7/demsar06a.html
- Reviews parametric and non-parametric tests for classifier comparison and concludes by recommending "the Wilcoxon signed ranks test for comparison of two classifiers and the Friedman test with the corresponding post-hoc tests for comparison of more classifiers over multiple data sets"; the standard citation for paired Wilcoxon comparison of two ML models across folds/datasets.

**5. Probability calibration — Platt scaling and isotonic regression (Methods 5.x — Probability calibration of Random Forest scores)**
- Platt, J. C. (1999). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. In A. J. Smola, P. Bartlett, B. Schölkopf, & D. Schuurmans (Eds.), *Advances in Large Margin Classifiers* (pp. 61–74). Cambridge, MA: MIT Press.
- Introduces sigmoid (Platt) scaling, fitting a logistic regression on a held-out set to map an uncalibrated classifier score to a posterior probability while preserving SVM sparsity; the original reference for Platt scaling.
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. In *Proceedings of the 22nd International Conference on Machine Learning (ICML 2005)*, pp. 625–632. ACM. https://doi.org/10.1145/1102351.1102430
- Empirically benchmarks ten algorithms (SVMs, neural nets, decision trees, memory-based learning, bagged trees, random forests, boosted trees, boosted stumps, naïve Bayes, and logistic regression) and shows that "maximum margin methods such as boosted trees and boosted stumps push probability mass away from 0 and 1 yielding a characteristic sigmoid shaped distortion in the predicted probabilities. Models such as Naive Bayes, which make unrealistic independence assumptions, push probabilities toward 0 and 1," and that after Platt scaling and isotonic regression "boosted trees, random forests, and SVMs predict the best probabilities"; the standard reference for both the score-distortion-toward-0.5 phenomenon in tree ensembles and for post-hoc calibration.

**6. AUC-PR under class imbalance (Methods 5.x — Choice of evaluation metric)**
- Davis, J., & Goadrich, M. (2006). The relationship between Precision-Recall and ROC curves. In *Proceedings of the 23rd International Conference on Machine Learning (ICML 2006)*, pp. 233–240. ACM. https://doi.org/10.1145/1143844.1143874
- Proves the dominance equivalence between ROC and PR space and shows that on highly skewed data PR curves give a more informative view of classifier performance because they directly involve precision; the foundational citation for preferring AUC-PR over AUC-ROC under class imbalance.
- Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
- Combines simulation experiments with a PubMed literature analysis of 63 papers retrieved by the query "Support Vector Machine AND Genome-wide AND NOT Association" (58 of which were categorised into 3 main and 13 sub-categories) to show that ROC plots can be deceptively optimistic under heavy class imbalance whereas PR plots remain informative; the modern empirical companion to Davis & Goadrich for justifying AUC-PR.

**7. NDCG (Methods 5.x — Ranking-based evaluation)**
- Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems*, 20(4), 422–446. https://doi.org/10.1145/582415.582418
- Introduces Discounted Cumulative Gain (DCG) and its normalised variant (NDCG) for evaluating ranked retrieval results under graded relevance; the canonical reference for using NDCG as a top-k ranking metric (applicable to ranking predicted positive-response panelists by predicted probability).

**8. Brier score (Methods 5.x — Probabilistic forecast scoring)**
- Brier, G. W. (1950). Verification of Forecasts Expressed in Terms of Probability. *Monthly Weather Review*, 78(1), 1–3. https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2
- Introduces the mean-squared-error-style proper scoring rule for probabilistic binary forecasts that is now universally called the Brier score; the original reference.

**9. Lift / gain chart (Methods 5.x — Top-k targeting metric)**
- Vuk, M., & Curk, T. (2006). ROC curve, lift chart and calibration plot. *Metodološki zvezki – Advances in Methodology and Statistics*, 3(1), 89–108. http://mrvar.fdv.uni-lj.si/pub/mz/mz3.1/vuk.pdf
- Provides a unified mathematical treatment of ROC curves, lift charts, and calibration plots for binary probabilistic classifiers, including a formal definition of Lift@k, the cumulative gains curve, and area-under-the-lift-curve; the commonly cited primary reference for lift/gain as an ML evaluation metric.
- Fallback / textbook alternative if a mainstream-publisher reference is preferred: Provost, F., & Fawcett, T. (2013). *Data Science for Business*. Sebastopol, CA: O'Reilly. ISBN 978-1-4493-6132-7. Chapter 8 ("Visualizing Model Performance") formally defines lift and cumulative response (gain) curves.

**10. Bootstrap confidence intervals (Methods 5.x — Uncertainty quantification)**
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Monographs on Statistics and Applied Probability 57. New York: Chapman & Hall/CRC. xvi + 436 pp. ISBN 978-0-412-04231-7.
- Provides the standard textbook treatment of the nonparametric bootstrap and the construction of percentile, basic, and BCa confidence intervals for an arbitrary estimator (such as a CV-averaged AUC-PR or Brier score); the canonical reference for bootstrap CIs around model-performance statistics.

### Methods 5.x — Model-internal techniques

**11. Gaussian Mixture Models and BIC for component selection (Methods 5.x — Clustering / latent groups)**
- McLachlan, G. J., & Peel, D. (2000). *Finite Mixture Models*. Wiley Series in Probability and Statistics. New York: John Wiley & Sons. xxii + 419 pp. https://doi.org/10.1002/0471721182. ISBN 978-0-471-00626-8.
- The comprehensive monograph reference for finite Gaussian mixture modelling via EM, including dedicated chapters on assessing the number of mixture components by BIC and other penalised-likelihood criteria; the canonical book-length citation for GMM with BIC-based model selection.
- Reynolds, D. A. (2009). Gaussian Mixture Models. In S. Z. Li & A. Jain (Eds.), *Encyclopedia of Biometrics* (pp. 659–663). Boston, MA: Springer. https://doi.org/10.1007/978-0-387-73003-5_196
- Concise, peer-reviewed encyclopedia chapter defining the GMM density, EM-based parameter estimation, and standard usage; useful as a compact secondary citation for the GMM definition itself.

**12. MDI / Gini-based variable importance bias in Random Forests (Methods 5.x — Feature-importance interpretation; Discussion 6.5 — Caveat on importance plots)**
- Strobl, C., Boulesteix, A.-L., Zeileis, A., & Hothorn, T. (2007). Bias in Random Forest Variable Importance Measures: Illustrations, Sources and a Solution. *BMC Bioinformatics*, 8, 25. https://doi.org/10.1186/1471-2105-8-25
- Demonstrates analytically and via simulation that Gini-impurity-based (MDI) variable-importance scores "are not reliable in situations where potential predictor variables vary in their scale of measurement or their number of categories" — i.e., they systematically favour continuous and high-cardinality categorical variables even when uninformative — and proposes a conditional permutation-importance remedy based on cforest; the standard reference for the MDI-bias caveat.

**13. AUC-PR — see entry 6 above (Davis & Goadrich 2006; Saito & Rehmsmeier 2015).**

**14. Class imbalance — cost-sensitive learning and balanced class weights (Methods 5.x — Imbalance handling)**
- He, H., & Garcia, E. A. (2009). Learning from Imbalanced Data. *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239
- A comprehensive critical review of the imbalanced-learning problem covering resampling (SMOTE, undersampling), cost-sensitive learning, kernel-based and active-learning approaches, and appropriate evaluation under imbalance; the standard high-level survey to cite for "imbalanced learning" methodology and balanced class weights.
- Japkowicz, N., & Stephen, S. (2002). The class imbalance problem: A systematic study. *Intelligent Data Analysis*, 6(5), 429–449. https://doi.org/10.3233/IDA-2002-6504
- A foundational systematic empirical study showing how class imbalance interacts with concept complexity and training-set size to degrade classifier performance (decision trees, MLPs, SVMs), and benchmarking basic resampling and cost-modifying remedies; complementary empirical citation alongside He & Garcia.

**15. SBERT / sentence-transformer embeddings (Methods 5.x — Text representation; Discussion 6.5 — Alternative embedding strategy)**
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, pp. 3982–3992. Hong Kong: Association for Computational Linguistics. https://doi.org/10.18653/v1/D19-1410
- Introduces Sentence-BERT (SBERT), a siamese / triplet-network fine-tuning of BERT producing 768-dimensional (BERT-base) sentence embeddings that can be compared with cosine similarity. The paper reports that "Finding the most similar pair in a collection of 10,000 sentences requires about 50 million inference computations (~65 hours) with BERT" but SBERT "reduces the effort for finding the most similar pair from 65 hours with BERT / RoBERTa to about 5 seconds"; the original reference for SBERT/sentence-transformer embeddings of short texts such as survey question stems.

### Related Work 2.1–2.4 — Survey methodology background

**16. Web-survey methodology overview (Related Work 2.1 — Online surveys)**
- Couper, M. P. (2000). Review: Web Surveys: A Review of Issues and Approaches. *Public Opinion Quarterly*, 64(4), 464–494. https://doi.org/10.1086/318641
- Classifies web-survey designs along the sampling/coverage dimension (entertainment polls, self-selected surveys, volunteer Internet panels, intercept surveys, list-based surveys, pre-recruited probability panels of Internet users, pre-recruited probability panels of the full population) and lays out the principal threats to inference for each; the standard introductory citation for web-survey methodology and types of online panels.

**17. Selection / nonresponse bias in web surveys (Related Work 2.2 — Sampling and nonresponse bias; Discussion 6.5 — External validity)**
- Bethlehem, J. (2010). Selection Bias in Web Surveys. *International Statistical Review*, 78(2), 161–188. https://doi.org/10.1111/j.1751-5823.2010.00112.x
- Decomposes the bias of web-survey estimators into under-coverage (the non-Internet population is excluded) and self-selection components, reviews adjustment weighting and reference-survey corrections, and concludes that "under-coverage problems may solve itself in the future, but that self-selection leads to unreliable survey outcomes"; the standard reference for selection / nonresponse bias in online panels.

**18. Panel attrition / fatigue beyond Callegaro et al. 2014 (Related Work 2.3 — Panel fatigue and attrition)**
- Lugtig, P. (2014). Panel Attrition: Separating Stayers, Fast Attriters, Gradual Attriters, and Lurkers. *Sociological Methods & Research*, 43(4), 699–723. https://doi.org/10.1177/0049124113520305
- Uses latent-class growth modelling on Dutch LISS-panel-style data to show that panel attrition is heterogeneous, with at least four qualitatively distinct response-pattern classes (stayers, fast attriters, gradual attriters, and "lurkers" who skip waves but later return); directly relevant for justifying individual-level (rather than population-average) modelling of wave-to-wave participation.

**19. Individual-level behavioural predictors of response propensity (Related Work 2.4 — Predicting individual response)**
- Kreuter, F., Olson, K., Wagner, J., Yan, T., Ezzati-Rice, T. M., Casas-Cordero, C., Lemay, M., Peytchev, A., Groves, R. M., & Raghunathan, T. E. (2010). Using proxy measures and other correlates of survey outcomes to adjust for non-response: examples from multiple surveys. *Journal of the Royal Statistical Society: Series A (Statistics in Society)*, 173(2), 389–407. https://doi.org/10.1111/j.1467-985X.2009.00621.x
- Empirically evaluates auxiliary variables — including interviewer observations, paradata, and other behavioural/contextual proxies — across five large surveys, showing that such auxiliary information is the key ingredient for joint correlation with both response propensity and key survey outcomes and therefore for effective non-response adjustment; the standard peer-reviewed citation for using behavioural rather than purely demographic predictors of individual survey participation.

## Recommendations

Map the sources to thesis sections as follows:

- **Related Work 2.1 (online panels & web surveys)**: Couper (2000).
- **Related Work 2.2 (sampling and nonresponse bias)**: Bethlehem (2010).
- **Related Work 2.3 (panel fatigue / attrition)**: Lugtig (2014), to extend Callegaro et al. (2014).
- **Related Work 2.4 (individual-level response propensity / paradata)**: Kreuter et al. (2010).
- **Related Work 2.5 (ML for survey outcomes / text)**: combine Kreuter et al. (2010) with Reimers & Gurevych (2019) if SBERT is part of the pipeline.
- **Methods 5.1 (cross-validation protocol)**: Bergmeir & Benítez (2012).
- **Methods 5.2 (significance testing)**: Ojala & Garriga (2010); Fisher (1925/1932); Demšar (2006).
- **Methods 5.3 (calibration)**: Platt (1999); Niculescu-Mizil & Caruana (2005).
- **Methods 5.4 (evaluation metrics)**: Davis & Goadrich (2006); Saito & Rehmsmeier (2015); Brier (1950); Järvelin & Kekäläinen (2002); Vuk & Curk (2006).
- **Methods 5.5 (uncertainty)**: Efron & Tibshirani (1993).
- **Methods 5.6 (GMM and BIC)**: McLachlan & Peel (2000); Reynolds (2009).
- **Methods 5.7 (class imbalance / balanced weights)**: He & Garcia (2009); Japkowicz & Stephen (2002).
- **Methods 5.8 (text embeddings, if used)**: Reimers & Gurevych (2019).
- **Discussion 6.5 (caveats and limitations)**: Strobl et al. (2007) for the MDI/Gini bias caveat on feature-importance plots; Bethlehem (2010) for the external-validity caveat; Lugtig (2014) for the heterogeneity-of-attrition caveat.

Benchmarks that would change the recommended set:
- If the thesis ends up using **only ROC-AUC** rather than AUC-PR, drop Davis & Goadrich (2006) and Saito & Rehmsmeier (2015) in favour of Bradley, A. P. (1997). The use of the area under the ROC curve in the evaluation of machine learning algorithms. *Pattern Recognition*, 30(7), 1145–1159.
- If the thesis adopts **conformal prediction** rather than the bootstrap for uncertainty, replace Efron & Tibshirani (1993) with Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. New York: Springer.
- If the lift/gain metric is dropped, omit Vuk & Curk (2006).
- If SBERT is dropped in favour of bag-of-words / TF-IDF text features, omit Reimers & Gurevych (2019).

## Caveats

- **Fisher (1932) vs Fisher (1925)**: The combined-probability test was introduced in Fisher's monograph *Statistical Methods for Research Workers*, whose first edition appeared in 1925 (Oliver & Boyd). Many secondary sources cite "Fisher 1932" because the method appears in §21.1 of the widely cited 4th edition (1932). Either citation is acceptable; use the edition you actually consulted, and be consistent throughout the thesis.
- **Vuk & Curk (2006)** is published in *Metodološki zvezki – Advances in Methodology and Statistics* (University of Ljubljana), which is peer-reviewed but lower-profile than ACM/Springer/IEEE outlets. If your supervisor prefers a mainstream-publisher reference, substitute Provost & Fawcett (2013) *Data Science for Business* (O'Reilly), Ch. 8, which formally defines lift and cumulative gains curves.
- **Platt (1999)** is a peer-reviewed chapter in the edited volume *Advances in Large Margin Classifiers* (MIT Press). Some bibliographies list the publication year as 2000 because of distribution delays; both 1999 and 2000 appear in citing literature. Use whichever year matches the printed copy you cite.
- **Japkowicz & Stephen (2002)**: page numbers occasionally appear in citation aggregators as "203–231"; the publisher record at IOS Press (DOI 10.3233/IDA-2002-6504) gives the correct pagination as 6(5):429–449.
- **Reynolds (2009)** is an encyclopedia entry rather than a research article; use McLachlan & Peel (2000) as the primary GMM citation and Reynolds (2009) only as a compact secondary citation for the GMM definition.
- **Niculescu-Mizil & Caruana (2005)** explicitly benchmarks ten algorithms (SVMs, neural nets, decision trees, memory-based learning, bagged trees, random forests, boosted trees, boosted stumps, naïve Bayes, and logistic regression). For the specific Random-Forest score-compression claim, both this paper and its companion Caruana & Niculescu-Mizil (2006) *ICML* "An Empirical Comparison of Supervised Learning Algorithms" can be cited together.
- All listed sources were verified against original publisher records (Elsevier, JMLR, ACM, Springer, Wiley, IEEE, PLOS, IOS Press, SAGE, AMS, MIT Press, Oxford Academic, University of Ljubljana, Chapman & Hall/CRC, Oliver & Boyd). None is hallucinated.