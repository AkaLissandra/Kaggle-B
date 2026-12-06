# thermal-v2 local prediction review

Decision: **retain-physics-predictor**.

Same five validation scenarios for all frozen models; equal scenario weights.

| Model | Mean MAE (K) | Improvement vs physics | Mean gate | Failed modes | Unmeasured modes |
|---|---:|---:|---|---:|---:|
| v2_mlp | 0.004250536 | +11.20% | True | 2 | 2 |
| v2_ridge | 0.005017056 | -4.82% | False | 5 | 2 |
| v1_ridge | 0.006367310 | -33.03% | False | 10 | 2 |
| v1_mlp | 0.009119769 | -90.53% | False | 8 | 2 |

Full per-case metrics, mode checks, fingerprints and v1/v2 coverage comparison are in review.json.

## Limitations

- Five already designated development cases from building 4; no untouched test score.
- 1152-step prediction collection under B0; not 8640-step paired control evaluation.
- Correlated zone-time rows do not establish statistical significance.
- Unmeasured required modes are not accepted as passed.
- The best mean-MAE model is insufficient if the mode review fails.

B0 remains the control baseline. No policy promotion, test opening or Kaggle notebook export.
