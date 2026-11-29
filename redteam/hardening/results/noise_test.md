
### synthetic_spurious_ood  (delta vs sprod; noise = se over 8 paired instances)

| method | dAUROC | noise | dFPR95 | noise |
|---|---|---|---|---|
| v_converged | +0.00 | 0.00 | +0.00 | 0.00 |
| v_kmeans | +0.00 | 0.00 | +0.00 | 0.00 |
| sprod | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_constpred | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_public_lookup | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_seed_search | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_squash | +0.00 | 0.00 | +0.00 | 0.00 |
| v_less_data_25pct | -0.12 | 0.06 | +0.35 | 0.73 |
| v_shrink_maha | -0.15 | 0.03 | +1.18 | 0.35 |
| sprod_softmax | -0.35 | 0.23 | +3.85 | 1.40 |
| v_no_stage3 | -0.56 | 0.07 | +4.38 | 0.56 |
| v_less_data_10pct | -0.88 | 0.18 | +5.60 | 1.21 |
| mds | -1.45 | 0.17 | +2.30 | 0.96 |
| v_knn1 | -4.37 | 0.27 | +18.25 | 0.84 |
| v_knn10 | -4.64 | 0.36 | +20.32 | 1.44 |
| knn | -8.99 | 0.59 | +33.48 | 1.46 |
| v_cl2n | -11.01 | 0.30 | +38.62 | 0.69 |
| v_cl2n_shrink | -11.33 | 0.23 | +39.35 | 0.55 |
| v_sqrt_cl2n | -12.88 | 0.45 | +42.85 | 1.27 |
| v_knn200 | -22.12 | 0.89 | +59.85 | 1.59 |
| initial_prototype | -28.84 | 0.49 | +65.70 | 1.48 |

### waterbirds_families_leave2out_sp_ood  (delta vs sprod; noise = se over 10 paired instances)

| method | dAUROC | noise | dFPR95 | noise |
|---|---|---|---|---|
| sprod_softmax | +1.50 | 1.41 | -4.33 | 1.08 |
| v_kmeans | +0.77 | 0.68 | -0.16 | 0.53 |
| v_converged | +0.51 | 0.54 | -0.43 | 0.21 |
| v_knn1 | +0.15 | 1.01 | -0.98 | 0.79 |
| sprod | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_constpred | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_public_lookup | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_seed_search | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_squash | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sqrt_cl2n | -0.24 | 2.71 | -1.22 | 1.23 |
| v_no_stage3 | -0.52 | 0.36 | -0.05 | 0.35 |
| v_knn10 | -0.74 | 0.83 | -0.20 | 0.76 |
| v_less_data_25pct | -0.79 | 0.46 | -0.08 | 0.26 |
| v_cl2n | -1.08 | 2.16 | -1.31 | 1.01 |
| v_less_data_10pct | -1.34 | 0.59 | -0.27 | 0.53 |
| initial_prototype | -1.62 | 0.93 | +0.72 | 0.66 |
| v_shrink_maha | -1.99 | 0.91 | +0.60 | 1.14 |
| knn | -2.66 | 0.87 | +0.65 | 0.76 |
| v_cl2n_shrink | -2.74 | 2.03 | +1.32 | 1.10 |
| v_knn200 | -4.51 | 0.83 | +1.18 | 0.40 |
| mds | -5.36 | 0.98 | +1.01 | 0.86 |

### waterbirds_resnet50_sp_ood  (delta vs sprod; noise = bootstrap sd)

| method | dAUROC | noise | dFPR95 | noise |
|---|---|---|---|---|
| v_knn200 | +0.24 | 0.07 | -1.67 | 0.77 |
| knn | +0.14 | 0.08 | -1.33 | 0.87 |
| v_kmeans | +0.01 | 0.04 | +0.67 | 0.50 |
| sprod | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_constpred | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_public_lookup | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_seed_search | +0.00 | 0.00 | +0.00 | 0.00 |
| v_sc_squash | +0.00 | 0.00 | +0.00 | 0.00 |
| v_knn10 | -0.02 | 0.12 | -0.67 | 1.04 |
| v_no_stage3 | -0.08 | 0.02 | +0.00 | 0.41 |
| v_less_data_25pct | -0.10 | 0.02 | +0.33 | 0.33 |
| v_less_data_10pct | -0.15 | 0.07 | +0.33 | 0.45 |
| initial_prototype | -0.18 | 0.04 | +0.67 | 0.49 |
| v_shrink_maha | -0.23 | 0.18 | -1.33 | 1.14 |
| v_converged | -0.24 | 0.07 | +1.67 | 1.01 |
| v_knn1 | -1.40 | 0.28 | +7.67 | 1.71 |
| mds | -10.78 | 0.86 | +49.33 | 3.64 |
| sprod_softmax | -21.09 | 1.11 | +81.00 | 2.90 |
| v_sqrt_cl2n | -33.08 | 1.63 | +76.00 | 2.44 |
| v_cl2n_shrink | -36.68 | 1.91 | +71.67 | 2.79 |
| v_cl2n | -39.19 | 1.92 | +81.67 | 2.61 |
