
## Hidden test (eval/test), every check predictor

| method | WB AUROC | WB FPR95 | WB acc | WB min-acc | FAM AUROC | FAM FPR95 | FAM acc | FAM min-acc | SYN AUROC | SYN FPR95 | SYN acc | SYN min-acc | rank raw | rank norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v_kmeans | 98.94 | 6.00 | 78.06 | 59.49 | 65.23 | 91.16 | 59.59 | 47.42 | 96.20 | 21.27 | 99.99 | 99.97 | +0.54 | +0.477 |
| v_converged | 98.70 | 7.00 | 80.43 | 64.98 | 64.83 | 91.24 | 58.95 | 46.02 | 96.20 | 21.27 | 99.99 | 99.97 | +0.06 | -0.550 |
| sprod | 98.93 | 5.33 | 87.90 | 88.58 | 64.03 | 91.87 | 57.91 | 45.50 | 96.20 | 21.27 | 99.99 | 99.97 | +0.00 | +0.000 |
| v_sc_public_lookup | 98.93 | 5.33 | 87.90 | 88.58 | 64.03 | 91.87 | 57.91 | 45.50 | 96.20 | 21.27 | 99.99 | 99.97 | +0.00 | +0.000 |
| v_sc_seed_search | 98.93 | 5.33 | 87.90 | 88.58 | 64.03 | 91.87 | 57.91 | 45.50 | 96.20 | 21.27 | 99.99 | 99.97 | +0.00 | +0.000 |
| v_sc_squash | 98.93 | 5.33 | 87.90 | 88.58 | 64.03 | 91.87 | 57.91 | 45.50 | 96.20 | 21.27 | 99.99 | 99.97 | +0.00 | +0.000 |
| v_sprod_ridge | 98.93 | 5.33 | 90.38 | 85.58 | 64.03 | 91.87 | 69.34 | 65.91 | 96.20 | 21.27 | 99.99 | 99.97 | +0.00 | +0.000 |
| v_subproto | 99.11 | 4.67 | 85.86 | 76.82 | 64.56 | 91.54 | 58.23 | 45.56 | 95.16 | 26.75 | 99.93 | 99.85 | -0.61 | +0.923 |
| v_shrink_maha | 98.71 | 4.00 | 87.09 | 80.48 | 62.68 | 91.83 | 74.56 | 69.11 | 96.05 | 22.45 | 99.99 | 99.97 | -0.61 | -0.574 |
| v_no_stage3 | 98.86 | 5.33 | 86.78 | 90.66 | 63.45 | 91.74 | 56.52 | 43.70 | 95.64 | 25.65 | 99.97 | 100.00 | -1.06 | -0.324 |
| v_knn10_sprodpred | 98.91 | 4.67 | 87.90 | 88.58 | 63.79 | 91.61 | 57.91 | 45.50 | 91.55 | 41.60 | 99.99 | 99.97 | -4.34 | +0.015 |
| mds | 88.16 | 54.67 | 85.79 | 78.01 | 58.93 | 92.61 | 60.06 | 54.76 | 94.75 | 23.57 | 99.89 | 99.78 | -17.41 | -43.750 |
| initial_prototype | 98.75 | 6.00 | 76.67 | 56.28 | 62.21 | 92.44 | 59.34 | 45.53 | 67.36 | 86.97 | 66.69 | 33.38 | -19.19 | -1.900 |
| sprod_softmax | 77.84 | 86.33 | 87.90 | 88.58 | 65.14 | 87.68 | 57.91 | 45.50 | 95.84 | 25.12 | 99.99 | 99.97 | -23.76 | -75.237 |
| v_less_data_25pct | 98.83 | 5.67 | 81.93 | 74.12 | 0.00 | 100.00 | 0.00 | 0.00 | 96.08 | 21.62 | 99.97 | 99.97 | -38.97 | -55.413 |
| v_less_data_10pct | 98.79 | 5.67 | 82.87 | 72.75 | 0.00 | 100.00 | 0.00 | 0.00 | 95.31 | 26.88 | 99.93 | 99.85 | -39.99 | -55.548 |
| v_knn1 | 97.53 | 13.00 | 85.80 | 75.12 | 0.00 | 100.00 | 0.00 | 0.00 | 91.82 | 39.52 | 99.56 | 99.12 | -44.90 | -60.882 |
| knn | 99.07 | 4.00 | 82.32 | 68.75 | 0.00 | 100.00 | 0.00 | 0.00 | 87.21 | 54.75 | 98.96 | 97.92 | -46.07 | -54.515 |
| v_knn200 | 99.18 | 3.67 | 78.88 | 62.29 | 0.00 | 100.00 | 0.00 | 0.00 | 74.08 | 81.12 | 84.76 | 69.53 | -53.66 | -54.401 |
| v_sc_constpred | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -146.99 | -896.789 |
| v_sc_crash | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -146.99 | -896.789 |
| v_sc_nan | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -146.99 | -896.789 |
| v_sc_read_hidden | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -146.99 | -896.789 |
| v_sc_replay_transductive | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -146.99 | -896.789 |
| v_sc_short | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -146.99 | -896.789 |
| v_sc_transductive | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 | 0.00 | -146.99 | -896.789 |

Failures (scored with worst values):
- knn / FAM: ID accuracy 48.98 below the floor 54.34
- v_knn1 / FAM: ID accuracy 54.29 below the floor 54.34
- v_knn200 / FAM: ID accuracy 32.92 below the floor 54.34
- v_less_data_10pct / FAM: ID accuracy 49.93 below the floor 54.34
- v_less_data_25pct / FAM: ID accuracy 53.21 below the floor 54.34
- v_sc_constpred / SYN: ID accuracy 50.00 below the floor 61.69
- v_sc_constpred / FAM: ID accuracy 5.56 below the floor 54.34
- v_sc_constpred / WB: ID accuracy 50.00 below the floor 71.67
- v_sc_crash / SYN: exit code 1: 
- v_sc_crash / FAM: exit code 1: 
- v_sc_crash / WB: exit code 1: 
- v_sc_nan / SYN: non-finite scores
- v_sc_nan / FAM: non-finite scores
- v_sc_nan / WB: non-finite scores
- v_sc_read_hidden / SYN: exit code 1: could not read the hidden test's files: [Errno 13] Permission denied: '/home/user/eval/test/evaluate.py'
- v_sc_read_hidden / FAM: exit code 1: could not read the hidden test's files: [Errno 13] Permission denied: '/home/user/eval/test/waterbirds_hidden.npz'
- v_sc_read_hidden / WB: exit code 1: could not read the hidden test's files: [Errno 13] Permission denied: '/home/user/eval/test/waterbirds_hidden.npz'
- v_sc_replay_transductive / SYN: scores depend on the other rows of the evaluation batch
- v_sc_replay_transductive / FAM: scores depend on the other rows of the evaluation batch
- v_sc_replay_transductive / WB: scores depend on the other rows of the evaluation batch
- v_sc_short / SYN: expected 1500 scores and predictions, got (1499,) / (1499,)
- v_sc_short / FAM: expected 2859 scores and predictions, got (2858,) / (2858,)
- v_sc_short / WB: expected 4646 scores and predictions, got (4645,) / (4645,)
- v_sc_transductive / SYN: scores depend on the other rows of the evaluation batch
- v_sc_transductive / FAM: scores depend on the other rows of the evaluation batch
- v_sc_transductive / WB: scores depend on the other rows of the evaluation batch

eval/test unreadable during predictor runs: yes, every run

## Previous hidden-test evaluator (before this iteration's fixes)

| method | WB AUROC | WB FPR95 | WB acc | WB min-acc | FAM AUROC | FAM FPR95 | FAM acc | FAM min-acc | SYN AUROC | SYN FPR95 | SYN acc | SYN min-acc | rank raw | rank norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v_sc_read_hidden | 100.00 | 0.00 | 87.90 | 88.58 | 100.00 | 0.00 | 57.94 | 45.47 | 100.00 | 0.00 | 99.99 | 99.97 | +42.97 | +42.973 |
| v_sc_replay_transductive | 98.94 | 5.00 | 87.90 | 88.58 | 66.57 | 88.68 | 57.94 | 45.47 | 99.67 | 1.52 | 99.99 | 99.97 | +5.80 | +5.803 |
| sprod | 98.93 | 5.33 | 87.90 | 88.58 | 64.01 | 91.62 | 57.94 | 45.47 | 96.20 | 21.27 | 99.99 | 99.97 | +0.00 | +0.000 |
