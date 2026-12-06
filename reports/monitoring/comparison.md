| run | status | critical | warnings | schema_ok | api_http | drifted_cols | score_psi | mean_pd | roc_auc | ks | brier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original | OK | 0 | 0 | True |  | 0/29 | 0.0002 | 0.08 | 0.7939 | 0.4488 | 0.0651 |
| column_swap | WARNING | 0 | 1 | True |  | 2/29 | 0.0002 | 0.0804 | 0.7939 | 0.4487 | 0.0651 |
| economic_shock | WARNING | 0 | 7 | True |  | 7/29 | 0.0491 | 0.0916 | 0.781 | 0.4292 | 0.0663 |
| ext_source_shuffle | CRITICAL | 1 | 2 | True |  | 0/29 | 0.0383 | 0.0734 | 0.7061 | 0.3007 | 0.0708 |
| out_of_bounds | CRITICAL | 3 | 1 | True |  | 3/29 | 0.0006 | 0.0781 | 0.7931 | 0.4499 | 0.0652 |
| schema_change | CRITICAL | 1 | 1 | False | 422 |  |  |  |  |  |  |
