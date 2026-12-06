# Thermal residual training pilot

Experiment: `thermal-v1`. Status: complete.

## Data and reproducibility

Seed: 42. Steps/scenario: 1152.
13 shared per-zone features; labels aligned with B0 applied[-2] before observer updates.
Scalers and predictors fit only sampled training rows. Same sample indices for Ridge/MLP.

| Split | Scenario | Rows | Action parity steps |
|---|---|---:|---:|
| train | building_train_1/fairbanks_1 | 44850 | 8 |
| train | building_train_1/singapore_8 | 44850 | 8 |
| validation | building_train_4/atlanta_5 | 62100 | 8 |

## Prediction metrics

| Split | Scenario | Model | MAE (K) | RMSE (K) | P95 (K) |
|---|---|---|---:|---:|---:|
| train | building_train_1/fairbanks_1 | persistence | 0.050940 | 0.167861 | 0.227814 |
| train | building_train_1/fairbanks_1 | physics | 0.011524 | 0.046362 | 0.042265 |
| train | building_train_1/fairbanks_1 | ridge | 0.012022 | 0.041811 | 0.038956 |
| train | building_train_1/fairbanks_1 | mlp | 0.005421 | 0.014800 | 0.020387 |
| train | building_train_1/singapore_8 | persistence | 0.011700 | 0.049855 | 0.018646 |
| train | building_train_1/singapore_8 | physics | 0.003343 | 0.008996 | 0.008519 |
| train | building_train_1/singapore_8 | ridge | 0.003538 | 0.007896 | 0.009951 |
| train | building_train_1/singapore_8 | mlp | 0.002395 | 0.005108 | 0.007323 |
| validation | building_train_4/atlanta_5 | persistence | 0.009183 | 0.037409 | 0.021637 |
| validation | building_train_4/atlanta_5 | physics | 0.004024 | 0.007937 | 0.013390 |
| validation | building_train_4/atlanta_5 | ridge | 0.003936 | 0.007246 | 0.011503 |
| validation | building_train_4/atlanta_5 | mlp | 0.004840 | 0.007960 | 0.015577 |

## Training

- ridge: 30000 fit rows, 0.01 s, seed 42; export parity error 0 K.
- mlp: 30000 fit rows, 6.84 s, seed 42; export parity error 0 K.
  Training warning: Stochastic Optimizer: Maximum iterations (60) reached and the optimization hasn't converged yet.

MLP loss history is stored in results.json and learning_curve.csv; its target is standardized.

## Decision

Best learned predictor: **ridge**. Validation MAE change versus physics: -2.19%.
Prediction gate (at least 5% improvement): **FAIL**.
No control candidate was promoted and no Kaggle score was measured.

## Limitations

- One validation scenario on a different development building; not an untouched test.
- 1152-step data collection, not a full-episode control comparison.
- Models evaluate on unchanged B0 trajectories with its causal online observer state.
- Action coverage comes only from B0; off-policy use and multi-step accuracy remain unmeasured.
- Predictors and scalers use no validation rows for fitting; validation selects between the fixed models.
