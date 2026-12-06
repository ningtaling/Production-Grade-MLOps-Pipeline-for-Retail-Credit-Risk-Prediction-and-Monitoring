# Production-Grade-MLOps-Pipeline-for-Retail-Credit-Risk-Prediction-and-Monitoring
Production-Grade MLOps Pipeline for Retail Credit Risk Prediction and Monitoring

**Stack:** MLflow 3.18 (MLOps platform: tracking, model logging, dataset lineage) · Feast 0.67 (feature store) · CodeCarbon 3.3 (emissions) · FLAML 2.7 (AutoML on MLflow) · H2O 3.46 AutoML.

**Task:** regression. Predict `total_lift = candj + snatch + deadlift + backsq` (lb). The four lifts only build the label; they are never used as features.

**Data:** `athletes.csv` has 423,006 rows. After cleaning, 29,920 athletes remain. Rows were dropped for missing lifts or survey answers, implausible height/weight/age/lifts, and "Decline to answer". The **same athlete-level 80/20 split (seed 42)** is used everywhere, so all hold-out numbers below are directly comparable.

All numbers below come from the included run on a 2-vCPU Intel Xeon VM. Speed and emissions will differ on other hardware.

```
athletes_mlops/
├── common.py                     cleaning + feature builders (v1, v2)
├── run_all.sh / requirements.txt
├── data/athletes.csv             (put the dataset here)
├── mlflow.db                     MLflow tracking store (all runs)
├── part_a/
│   ├── feature_repo/             Feast repo: feature_store.yaml, definitions.py (entity, 2 feature views, 2 feature services)
│   ├── 01_build_features.py      clean -> v1/v2 parquet -> feast apply -> materialize to online store
│   ├── 02_run_experiments.py     pull features FROM FEAST -> train 4 runs -> log to MLflow + CodeCarbon
│   ├── 03_compare_experiments.py read runs back from MLflow -> comparison charts/tables
│   └── outputs/                  per-run plots, emissions.csv, comparison/
└── part_b/
    ├── 01_flaml_automl_mlflow.py FLAML AutoML logged to MLflow
    ├── 02_h2o_automl.py          H2O AutoML (also logged to MLflow)
    └── outputs/{flaml,h2o}/      reports, leaderboards, importance, emissions
```

Run everything with `bash run_all.sh`, then use `mlflow ui --backend-store-uri sqlite:///mlflow.db` to browse.

---

## Part A: Feature store with an ML pipeline

### Feature store design (Feast)
* **Entity** `athlete` (join key `athlete_id`). The offline store is parquet files; the online store is SQLite.
* **Two versioned feature views**, each exposed through a **FeatureService**:

| Version | FeatureView / FeatureService | # features | Contents |
|---|---|---|---|
| v1 | `athlete_features_v1` / `athletes_v1` | 4 | age, height, weight, is_male |
| v2 | `athlete_features_v2` / `athletes_v2` | 52 | v1 + BMI + experience_years (from `howlong`) + multi-hot survey answers (eat, train, background, experience, schedule; options with ≥200 athletes) + one-hot region |

* The training pipeline never reads the CSV. It calls `store.get_historical_features(entity_df=labels, features=store.get_feature_service("athletes_vX"))`, a point-in-time join from the offline store. Each MLflow run records the feature service, the feature view, and the dataset (`mlflow.log_input`), so every model can be traced back to the exact feature version.

### Experiments (same algorithm, no AutoML)
The algorithm is `RandomForestRegressor`. The 2×2 grid:
* **hp1_shallow**: 100 trees, max_depth=10, min_samples_leaf=1, max_features=1.0
* **hp2_deep_sqrt**: 300 trees, unlimited depth, min_samples_leaf=10, max_features="sqrt"

### Quantitative comparison (hold-out test set, n=5,984)
| run | features | test RMSE | test MAE | test R² | 3-fold CV RMSE | train time (s) | predict (ms/row) | energy (Wh) | CO₂-eq (mg) |
|---|---|---|---|---|---|---|---|---|---|
| rf_v1_hp1_shallow | v1 (4) | 168.9 | 130.3 | 0.631 | 166.5 | 0.81 | 0.0073 | 0.013 | 4.7 |
| rf_v1_hp2_deep_sqrt | v1 (4) | 168.9 | 130.1 | 0.631 | 166.1 | 1.72 | 0.0259 | 0.027 | 9.8 |
| **rf_v2_hp1_shallow** | v2 (52) | **145.3** | **111.3** | **0.727** | **144.2** | 3.40 | 0.0093 | 0.052 | 19.2 |
| rf_v2_hp2_deep_sqrt | v2 (52) | 146.0 | 112.3 | 0.725 | 146.1 | 2.54 | 0.0263 | 0.036 | 13.4 |

**Takeaways**
* **The feature version matters far more than the hyperparameters.** Going from v1 to v2 cuts RMSE by about 23 lb (−14%) and raises R² from 0.63 to 0.73. The two hyperparameter sets differ by under 1 lb within each feature version.
* With only 4 features, the two hyperparameter sets end up at the same accuracy. The data, not model capacity, limits v1.
* hp1 (all features considered at each split, depth 10, 100 trees) is the best v2 model. hp2 (sqrt feature sampling, 300 trees) is slightly worse but cheaper to train on 52 features, and about 3× slower to predict because it has 3× more trees.

### Qualitative comparison (plots in `part_a/outputs/comparison/`)
* `grid_pred_vs_actual.png`: the v1 clouds form two horizontal bands (male and female). With only body size and sex, the model predicts close to the sex-and-weight average. The v2 clouds form one continuous band along the diagonal.
* `residuals_overlay.png` / `grid_residuals.png`: v2 residuals are visibly narrower. All models under-predict the strongest athletes (right tail), a regression-to-the-mean effect.
* `grid_feature_importance.png`: `is_male` dominates every model. With hp1, the tree concentrates on `is_male`. With hp2's sqrt sampling, importance is spread across weight, height and BMI. In v2, coaching/experience survey answers (trains others, Level-1 certificate, started alone vs at an affiliate) and experience_years add signal.

### Carbon emissions (`emissions_comparison.png`, `rmse_vs_emissions.png`)
CodeCarbon `OfflineEmissionsTracker` was wrapped around fit + 3-fold CV, using the USA grid intensity and machine-level CPU+RAM power.
* Emissions run from **4.7 to 19.2 mg CO₂-eq** per experiment and scale with compute time. v2 runs emit 1.4–4× more than v1 because they have 13× more features.
* Best accuracy per unit of carbon: **rf_v2_hp2** gets within 0.7 lb of the best RMSE for 30% less CO₂ than rf_v2_hp1.
* For context, one AutoML search in Part B emitted about 250 mg, which is 13–55× more than any single Part A run.

---

## Part B: AutoML

### Platform AutoML: FLAML tracked in MLflow (`part_b/01_flaml_automl_mlflow.py`)
Open-source MLflow has no built-in AutoML engine; that is a Databricks-only feature. The standard way to do AutoML on MLflow is **FLAML**, which logs every trial as a nested MLflow run and logs the best pipeline as an MLflow model. Settings: 150 s budget, 5-fold CV, metric RMSE, same v2 features and split as Part A.

### H2O AutoML (`part_b/02_h2o_automl.py`)
Settings: `H2OAutoML(max_runtime_secs=150, nfolds=5, sort_metric="RMSE", seed=42)`. Leaderboards include `training_time_ms` and `predict_time_per_row_ms`. Results are also logged to MLflow.

### Q3: Data insights
* 29,920 usable athletes out of 423k. Most raw rows are nearly empty (75%+ missing lifts), and many entries are impossible values (e.g. heights and lifts of 8,388,607, a sentinel).
* total_lift: mean 1,018 lb, median 1,040, sd 278. Bimodal by sex: men average 1,140 lb (n=21,746) and women 693 lb (n=8,174).
* Strongest correlations with total_lift: is_male (+0.72), weight (+0.62), height (+0.53), BMI (+0.43). Next come survey answers on how athletes started and coach: started alone (+0.28) vs with a coach at an affiliate (−0.27), trains other people (+0.25), writes own programming (+0.24), Level-1 certificate (+0.23), no athletic background (−0.22).
* AutoML-specific: gradient-boosted trees dominate both platforms' leaderboards. Linear models (FLAML sgd, H2O GLM) trail by 10–60 lb, so the relationship is non-linear (sex × body-size interactions). H2O's `varimp_heatmap.png` shows every model family agrees that is_male and weight are the main drivers.

### Q4: Top 5 features
| Rank | FLAML (XGBoost gain importance) | H2O (best base model GBM_1, varimp) |
|---|---|---|
| 1 | is_male (0.558) | is_male (53.7%) |
| 2 | experience: completed CrossFit Level-1 certificate (0.065) | weight (13.7%) |
| 3 | experience: I train other people (0.046) | bmi (8.0%) |
| 4 | background: no athletic background besides CrossFit (0.039) | height (4.9%) |
| 5 | weight (0.038) | age (4.7%) |

XGBoost's gain importance favours binary features that produce clean splits. A permutation-importance cross-check on FLAML's best model gives is_male, bmi, age, weight, experience_years, which is much closer to H2O's ranking.

### Q5: Top 3 models by validation score (5-fold CV RMSE, lb)
**All 52 features**
| # | FLAML | CV RMSE | test RMSE | H2O | CV RMSE | test RMSE |
|---|---|---|---|---|---|---|
| 1 | xgboost | 137.9 | 139.8 | StackedEnsemble_BestOfFamily_3 | 138.7 | 139.9 |
| 2 | lgbm | 138.5 | 140.2 | StackedEnsemble_AllModels_2 | 138.7 | 139.9 |
| 3 | xgb_limitdepth | 140.4 | 141.9 | StackedEnsemble_AllModels_1 | 138.8 | 139.9 |

(H2O's best single model is GBM_1 at 139.1 CV.)

**Top-3 features only.** FLAML used is_male, Level-1 certificate, and trains other people. H2O used is_male, weight, and bmi.
| # | FLAML | CV RMSE | H2O | CV RMSE |
|---|---|---|---|---|
| 1 | xgboost | 182.4 | StackedEnsemble_AllModels_3 | 174.4 |
| 2 | xgb_limitdepth | 182.4 | StackedEnsemble_BestOfFamily_4 | 174.4 |
| 3 | rf | 182.4 | XGBoost_grid_1_model_4 | 174.4 |

Dropping to 3 features costs about 35–45 lb of RMSE. H2O's top-3 features (body size) beat FLAML's (binary survey flags), which supports the permutation-importance cross-check above.

### Q6: Top 3 models by speed (training time of the final model)
**All features**
| # | FLAML | train s | CV RMSE | H2O | train s | CV RMSE |
|---|---|---|---|---|---|---|
| 1 | xgb_limitdepth | 0.12 | 140.4 | GLM_1 | 0.18 | 148.3 |
| 2 | extra_tree | 0.14 | 153.5 | DeepLearning_1 | 0.34 | 147.6 |
| 3 | rf | 0.15 | 149.7 | GBM_grid_1_model_1 | 0.35 | 164.9 |

**Top-3 features**
| # | FLAML | train s | CV RMSE | H2O | train s | CV RMSE |
|---|---|---|---|---|---|---|
| 1 | xgb_limitdepth | 0.020 | 182.4 | GBM_grid_1_model_10 | 0.020 | 261.7 |
| 2 | sgd | 0.041 | 192.4 | GLM_1 | 0.026 | 183.0 |
| 3 | extra_tree | 0.055 | 182.4 | XGBoost_grid_1_model_15 | 0.252 | 174.9 |

Prediction latency is in the leaderboard CSVs. The fastest models score 0.0003–0.002 ms/row; H2O stacked ensembles are about 0.016–0.03 ms/row. H2O's StackedEnsemble training time excludes its base models, so ensembles were not counted as "fast".

### Q7: AutoML vs the Part A model (best: rf_v2_hp1_shallow)
| Model | CV RMSE | test RMSE | final-model train time | predict ms/row | search/experiment CO₂ |
|---|---|---|---|---|---|
| Part A RF v2 hp1 | 144.2 (3-fold) | 145.3 | 3.4 s | 0.009 | 19 mg |
| FLAML xgboost | 137.9 | 139.8 | 3.4 s | 0.012 | 257 mg (150 s search) |
| FLAML lgbm | 138.5 | 140.2 | 0.34 s | 0.006 | (same search) |
| H2O StackedEnsemble leader | 138.7 | 139.9 | 0.43 s + all base models | 0.016 | 254 mg (150 s search) |

* **Validation score:** both AutoML winners are about 5.5 lb (≈4%) better on the same hold-out set. The gain comes from switching to gradient boosting, not from new features. Same-family results agree: FLAML's tuned RF (CV 149.7) and H2O's DRF (147.6) are close to my RF (144.2).
* **Speed:** FLAML's LightGBM is 10× faster to train than my RF and almost as accurate as the best model. xgb_limitdepth is about 30× faster and still about 3 lb better on RMSE. Finding them, though, took a 150 s search per platform versus 3–10 s for one Part A run, which is about 13–55× more CO₂.
* The best trade-off for production is a LightGBM model trained on v2 features from the feature store.

### Q8: No-code, low-code or full-code?
* **MLflow + FLAML: low-code.** The whole search is one call, `AutoML().fit(X, y, task="regression", time_budget=150)`. FLAML picks learners, hyperparameters, CV and early stopping, and logs trials to MLflow automatically. You still write Python to prepare data and read results, so it isn't no-code. MLflow itself (tracking, model registry) is a code-first library with a read-only UI. (Databricks' managed MLflow AutoML adds a no-code UI, but it is not part of open-source MLflow.)
* **H2O AutoML: low-code.** From Python/R it is `H2OAutoML(max_runtime_secs=...).train(...)` plus leaderboard and explain helpers. H2O Flow (the web UI on port 54321) can run the same AutoML no-code by point-and-click.

### Q9: H2O AutoML repeat of steps 2–5
Covered in the H2O columns above. Full output is in `part_b/outputs/h2o/h2o_report.md`, the leaderboard CSVs, `varimp_heatmap.png` and `model_correlation_heatmap.png`.

---
### Implementation notes
* MLflow ≥3 saves sklearn models with **skops** by default. Part A passes `skops_trusted_types=["sklearn.tree._tree.Tree"]`. FLAML's pipeline can't be stored in skops format, so the FLAML script switches MLflow's default to cloudpickle. This is safe because the models are produced locally by the same process.
* CodeCarbon runs in offline mode with `country_iso_code="USA"`. On a VM without RAPL/power counters it estimates CPU power from the CPU model's TDP × utilisation, so treat absolute values as estimates and the ratios between runs as the useful signal.
