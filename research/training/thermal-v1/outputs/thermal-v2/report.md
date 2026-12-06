# Thermal residual training pilot

Experiment: `thermal-v2`. Status: complete.

## Data and reproducibility

Seed: 42. Steps/scenario: 1152.
13 shared per-zone features; labels aligned with B0 applied[-2] before observer updates.
Scalers and predictors fit only sampled training rows. Same sample indices for Ridge/MLP.

| Split | Scenario | Rows | Action parity steps |
|---|---|---:|---:|
| train | building_train_1/atlanta_2 | 44850 | 8 |
| train | building_train_1/denver_7 | 44850 | 8 |
| train | building_train_1/fairbanks_1 | 44850 | 8 |
| train | building_train_1/phoenix_5 | 44850 | 8 |
| train | building_train_1/singapore_8 | 44850 | 8 |
| train | building_train_2/atlanta_3 | 97750 | 8 |
| train | building_train_2/denver_8 | 97750 | 8 |
| train | building_train_2/fairbanks_2 | 97750 | 8 |
| train | building_train_2/phoenix_6 | 97750 | 8 |
| train | building_train_2/singapore_1 | 97750 | 8 |
| validation | building_train_4/atlanta_5 | 62100 | 8 |
| validation | building_train_4/denver_2 | 62100 | 8 |
| validation | building_train_4/fairbanks_4 | 62100 | 8 |
| validation | building_train_4/phoenix_8 | 62100 | 8 |
| validation | building_train_4/singapore_3 | 62100 | 8 |

## Prediction metrics

| Split | Scenario | Model | MAE (K) | RMSE (K) | P95 (K) |
|---|---|---|---:|---:|---:|
| train | building_train_1/atlanta_2 | persistence | 0.010247 | 0.028843 | 0.025974 |
| train | building_train_1/atlanta_2 | physics | 0.002498 | 0.007020 | 0.008442 |
| train | building_train_1/atlanta_2 | ridge | 0.003402 | 0.006431 | 0.010145 |
| train | building_train_1/atlanta_2 | mlp | 0.002887 | 0.005955 | 0.009715 |
| train | building_train_1/denver_7 | persistence | 0.012677 | 0.032428 | 0.029602 |
| train | building_train_1/denver_7 | physics | 0.003809 | 0.009993 | 0.010804 |
| train | building_train_1/denver_7 | ridge | 0.004338 | 0.008908 | 0.014716 |
| train | building_train_1/denver_7 | mlp | 0.003553 | 0.007897 | 0.012269 |
| train | building_train_1/fairbanks_1 | persistence | 0.050940 | 0.167861 | 0.227814 |
| train | building_train_1/fairbanks_1 | physics | 0.011524 | 0.046362 | 0.042265 |
| train | building_train_1/fairbanks_1 | ridge | 0.012051 | 0.044748 | 0.033481 |
| train | building_train_1/fairbanks_1 | mlp | 0.009244 | 0.030303 | 0.030988 |
| train | building_train_1/phoenix_5 | persistence | 0.024754 | 0.100249 | 0.036546 |
| train | building_train_1/phoenix_5 | physics | 0.006042 | 0.017637 | 0.013357 |
| train | building_train_1/phoenix_5 | ridge | 0.005946 | 0.016686 | 0.015550 |
| train | building_train_1/phoenix_5 | mlp | 0.004411 | 0.011404 | 0.013781 |
| train | building_train_1/singapore_8 | persistence | 0.011700 | 0.049855 | 0.018646 |
| train | building_train_1/singapore_8 | physics | 0.003343 | 0.008996 | 0.008519 |
| train | building_train_1/singapore_8 | ridge | 0.003504 | 0.008309 | 0.009193 |
| train | building_train_1/singapore_8 | mlp | 0.003152 | 0.006399 | 0.009517 |
| train | building_train_2/atlanta_3 | persistence | 0.015326 | 0.040046 | 0.044817 |
| train | building_train_2/atlanta_3 | physics | 0.006448 | 0.013653 | 0.023889 |
| train | building_train_2/atlanta_3 | ridge | 0.007427 | 0.012727 | 0.025295 |
| train | building_train_2/atlanta_3 | mlp | 0.004583 | 0.008292 | 0.015438 |
| train | building_train_2/denver_8 | persistence | 0.033220 | 0.098695 | 0.087253 |
| train | building_train_2/denver_8 | physics | 0.010200 | 0.027316 | 0.043309 |
| train | building_train_2/denver_8 | ridge | 0.009512 | 0.024558 | 0.036510 |
| train | building_train_2/denver_8 | mlp | 0.007498 | 0.020393 | 0.027168 |
| train | building_train_2/fairbanks_2 | persistence | 0.052614 | 0.124490 | 0.248566 |
| train | building_train_2/fairbanks_2 | physics | 0.014259 | 0.035127 | 0.053997 |
| train | building_train_2/fairbanks_2 | ridge | 0.013779 | 0.031959 | 0.047445 |
| train | building_train_2/fairbanks_2 | mlp | 0.009742 | 0.025329 | 0.032177 |
| train | building_train_2/phoenix_6 | persistence | 0.030948 | 0.108586 | 0.061937 |
| train | building_train_2/phoenix_6 | physics | 0.009175 | 0.020767 | 0.030445 |
| train | building_train_2/phoenix_6 | ridge | 0.008190 | 0.020663 | 0.028191 |
| train | building_train_2/phoenix_6 | mlp | 0.005575 | 0.016712 | 0.018155 |
| train | building_train_2/singapore_1 | persistence | 0.013342 | 0.047915 | 0.024902 |
| train | building_train_2/singapore_1 | physics | 0.004132 | 0.009101 | 0.015469 |
| train | building_train_2/singapore_1 | ridge | 0.003989 | 0.007996 | 0.013429 |
| train | building_train_2/singapore_1 | mlp | 0.003466 | 0.006373 | 0.010999 |
| validation | building_train_4/atlanta_5 | persistence | 0.009183 | 0.037409 | 0.021637 |
| validation | building_train_4/atlanta_5 | physics | 0.004024 | 0.007937 | 0.013390 |
| validation | building_train_4/atlanta_5 | ridge | 0.004138 | 0.007803 | 0.012768 |
| validation | building_train_4/atlanta_5 | mlp | 0.003629 | 0.006254 | 0.010754 |
| validation | building_train_4/denver_2 | persistence | 0.025748 | 0.072588 | 0.063478 |
| validation | building_train_4/denver_2 | physics | 0.007592 | 0.018669 | 0.025381 |
| validation | building_train_4/denver_2 | ridge | 0.007217 | 0.016877 | 0.024353 |
| validation | building_train_4/denver_2 | mlp | 0.006118 | 0.015391 | 0.020050 |
| validation | building_train_4/fairbanks_4 | persistence | 0.016046 | 0.047580 | 0.035950 |
| validation | building_train_4/fairbanks_4 | physics | 0.004742 | 0.011930 | 0.016044 |
| validation | building_train_4/fairbanks_4 | ridge | 0.004812 | 0.010118 | 0.016075 |
| validation | building_train_4/fairbanks_4 | mlp | 0.004171 | 0.009366 | 0.013619 |
| validation | building_train_4/phoenix_8 | persistence | 0.010887 | 0.029633 | 0.036652 |
| validation | building_train_4/phoenix_8 | physics | 0.004296 | 0.008808 | 0.015579 |
| validation | building_train_4/phoenix_8 | ridge | 0.005103 | 0.008755 | 0.017624 |
| validation | building_train_4/phoenix_8 | mlp | 0.004070 | 0.007513 | 0.013881 |
| validation | building_train_4/singapore_3 | persistence | 0.013729 | 0.059242 | 0.025909 |
| validation | building_train_4/singapore_3 | physics | 0.003279 | 0.008242 | 0.009949 |
| validation | building_train_4/singapore_3 | ridge | 0.003815 | 0.008935 | 0.010078 |
| validation | building_train_4/singapore_3 | mlp | 0.003265 | 0.006362 | 0.009437 |

## Training

- ridge: 30000 fit rows, 0.04 s, seed 42; export parity error 0 K.
- mlp: 30000 fit rows, 18.34 s, seed 42; export parity error 0 K.
  Training warning: Stochastic Optimizer: Maximum iterations (60) reached and the optimization hasn't converged yet.

MLP loss history is stored in results.json and learning_curve.csv; its target is standardized.

## Decision

Best learned predictor: **mlp**. Validation MAE change versus physics: -11.20%.
Prediction gate (at least 5% improvement): **PASS**.
No control candidate was promoted and no Kaggle score was measured.

## Limitations

- 5 validation scenarios on separate development buildings; not an untouched test.
- 1152-step data collection, not a full-episode control comparison.
- Models evaluate on unchanged B0 trajectories with its causal online observer state.
- Action coverage comes only from B0; off-policy use and multi-step accuracy remain unmeasured.
- Predictors and scalers use no validation rows for fitting; validation selects between the fixed models.
