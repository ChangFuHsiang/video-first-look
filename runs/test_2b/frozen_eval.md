# Frozen operating points on test — Qwen/Qwen3-VL-2B-Thinking

test items with trajectories+probes: 594 of 600; frozen at 2026-12-12T12:04:03 (dev n=200, ids sha1 66a17ea220…)

### All test items

| policy | OP | test acc | test tokens | probes | dev acc | dev tokens |
|---|---|---|---|---|---|---|
| B0_always_think | OP1 | 64.0% | 781 | 1.00 | 64.0% | 1054 |
| B1_no_think (OP1 not met on dev) | OP1 | 57.2% | 0 | 1.00 | 60.0% | 0 |
| B1_no_think | OP2 | 57.2% | 0 | 1.00 | 60.0% | 0 |
| B3_budget (OP1 not met on dev) | OP1 | 63.5% | 498 | 1.00 | 63.0% | 557 |
| B3_budget | OP2 | 63.5% | 498 | 1.00 | 63.0% | 557 |
| B4_s2f (OP1 not met on dev) | OP1 | 59.9% | 99 | 1.00 | 61.5% | 105 |
| B4_s2f | OP2 | 59.9% | 99 | 1.00 | 61.5% | 105 |
| B5_deer | OP1 | 63.5% | 505 | 3.94 | 64.0% | 673 |
| B5_deer | OP2 | 61.3% | 276 | 2.32 | 63.0% | 339 |
| B6_relay1 (OP1 not met on dev) | OP1 | 63.8% | 525 | 3.19 | 63.0% | 680 |
| B6_relay1 | OP2 | 63.3% | 429 | 2.74 | 62.0% | 566 |
| B7_va_gate | OP1 | 64.0% | 640 | 1.67 | 63.5% | 843 |
| B7_va_gate | OP2 | 62.1% | 387 | 1.33 | 62.5% | 498 |
| B8_hybrid (OP1 not met on dev) | OP1 | 63.6% | 461 | 4.54 | 63.0% | 628 |
| B8_hybrid | OP2 | 60.8% | 211 | 2.71 | 62.5% | 251 |
| EGEE (OP1 not met on dev) | OP1 | 62.0% | 279 | 2.57 | 62.5% | 317 |
| EGEE | OP2 | 62.0% | 279 | 2.57 | 62.5% | 317 |
| EGEE_zero_tune (OP1 not met on dev) | OP1 | 61.4% | 206 | 4.59 | 61.5% | 240 |
| EGEE_zero_tune | OP2 | 61.4% | 206 | 4.59 | 61.5% | 240 |
| A3_no_evidence_check (OP1 not met on dev) | OP1 | 63.0% | 315 | 6.47 | 61.0% | 380 |
| A3_no_evidence_check | OP2 | 63.0% | 315 | 6.47 | 61.0% | 380 |
| A5_conf_revert (OP1 not met on dev) | OP1 | 61.1% | 321 | 6.60 | 62.5% | 399 |
| A5_conf_revert | OP2 | 61.1% | 321 | 6.60 | 62.5% | 399 |
| A6_blank_prior (OP1 not met on dev) | OP1 | 62.1% | 270 | 6.04 | 60.0% | 350 |
| A6_blank_prior | OP2 | 62.1% | 270 | 6.04 | 60.0% | 350 |

### Paired comparisons (row policy minus reference), all test items

| policy | OP | vs | acc diff | 90% CI | McNemar p | only row correct / only ref correct | token ratio |
|---|---|---|---|---|---|---|---|
| B0_always_think | OP1 | B3_budget OP1 | +0.5pt | [-0.3, +1.5] | 0.549 | 7 / 4 | 1.57 |
| B0_always_think | OP1 | B4_s2f OP1 | +4.0pt | [+1.5, +6.6] | 0.014 | 56 / 32 | 7.90 |
| B0_always_think | OP1 | B5_deer OP1 | +0.5pt | [-0.3, +1.5] | 0.549 | 7 / 4 | 1.55 |
| B1_no_think | OP1 | B0_always_think OP1 | -6.7pt | [-9.6, -4.0] | 0.000 | 35 / 75 | 0.00 |
| B1_no_think | OP1 | B3_budget OP1 | -6.2pt | [-9.1, -3.5] | 0.000 | 33 / 70 | 0.00 |
| B1_no_think | OP1 | B4_s2f OP1 | -2.7pt | [-4.9, -0.7] | 0.052 | 22 / 38 | 0.00 |
| B1_no_think | OP1 | B5_deer OP1 | -6.2pt | [-9.1, -3.7] | 0.000 | 33 / 70 | 0.00 |
| B1_no_think | OP2 | B0_always_think OP1 | -6.7pt | [-9.6, -4.0] | 0.000 | 35 / 75 | 0.00 |
| B1_no_think | OP2 | B3_budget OP1 | -6.2pt | [-9.1, -3.5] | 0.000 | 33 / 70 | 0.00 |
| B1_no_think | OP2 | B4_s2f OP1 | -2.7pt | [-4.9, -0.7] | 0.052 | 22 / 38 | 0.00 |
| B1_no_think | OP2 | B5_deer OP1 | -6.2pt | [-9.1, -3.7] | 0.000 | 33 / 70 | 0.00 |
| B3_budget | OP1 | B0_always_think OP1 | -0.5pt | [-1.5, +0.3] | 0.549 | 4 / 7 | 0.64 |
| B3_budget | OP1 | B4_s2f OP1 | +3.5pt | [+1.0, +6.1] | 0.024 | 50 / 29 | 5.04 |
| B3_budget | OP1 | B5_deer OP1 | +0.0pt | [-1.0, +1.2] | 1.000 | 8 / 8 | 0.99 |
| B3_budget | OP2 | B0_always_think OP1 | -0.5pt | [-1.5, +0.3] | 0.549 | 4 / 7 | 0.64 |
| B3_budget | OP2 | B4_s2f OP1 | +3.5pt | [+1.0, +6.1] | 0.024 | 50 / 29 | 5.04 |
| B3_budget | OP2 | B5_deer OP1 | +0.0pt | [-1.0, +1.2] | 1.000 | 8 / 8 | 0.99 |
| B4_s2f | OP1 | B0_always_think OP1 | -4.0pt | [-6.6, -1.5] | 0.014 | 32 / 56 | 0.13 |
| B4_s2f | OP1 | B3_budget OP1 | -3.5pt | [-6.1, -1.0] | 0.024 | 29 / 50 | 0.20 |
| B4_s2f | OP1 | B5_deer OP1 | -3.5pt | [-6.1, -1.0] | 0.022 | 28 / 49 | 0.20 |
| B4_s2f | OP2 | B0_always_think OP1 | -4.0pt | [-6.6, -1.5] | 0.014 | 32 / 56 | 0.13 |
| B4_s2f | OP2 | B3_budget OP1 | -3.5pt | [-6.1, -1.0] | 0.024 | 29 / 50 | 0.20 |
| B4_s2f | OP2 | B5_deer OP1 | -3.5pt | [-6.1, -1.0] | 0.022 | 28 / 49 | 0.20 |
| B5_deer | OP1 | B0_always_think OP1 | -0.5pt | [-1.5, +0.3] | 0.549 | 4 / 7 | 0.65 |
| B5_deer | OP1 | B3_budget OP1 | +0.0pt | [-1.2, +1.0] | 1.000 | 8 / 8 | 1.01 |
| B5_deer | OP1 | B4_s2f OP1 | +3.5pt | [+1.0, +6.1] | 0.022 | 49 / 28 | 5.10 |
| B5_deer | OP2 | B0_always_think OP1 | -2.7pt | [-4.5, -1.0] | 0.017 | 12 / 28 | 0.35 |
| B5_deer | OP2 | B3_budget OP1 | -2.2pt | [-4.0, -0.3] | 0.066 | 15 / 28 | 0.55 |
| B5_deer | OP2 | B4_s2f OP1 | +1.3pt | [-0.7, +3.4] | 0.322 | 29 / 21 | 2.79 |
| B6_relay1 | OP1 | B0_always_think OP1 | -0.2pt | [-0.7, +0.3] | 1.000 | 1 / 2 | 0.67 |
| B6_relay1 | OP1 | B3_budget OP1 | +0.3pt | [-0.5, +1.2] | 0.754 | 6 / 4 | 1.05 |
| B6_relay1 | OP1 | B4_s2f OP1 | +3.9pt | [+1.3, +6.4] | 0.017 | 54 / 31 | 5.31 |
| B6_relay1 | OP1 | B5_deer OP1 | +0.3pt | [-0.3, +1.2] | 0.727 | 5 / 3 | 1.04 |
| B6_relay1 | OP2 | B0_always_think OP1 | -0.7pt | [-1.5, +0.0] | 0.289 | 2 / 6 | 0.55 |
| B6_relay1 | OP2 | B3_budget OP1 | -0.2pt | [-1.2, +0.8] | 1.000 | 6 / 7 | 0.86 |
| B6_relay1 | OP2 | B4_s2f OP1 | +3.4pt | [+0.8, +5.9] | 0.035 | 51 / 31 | 4.34 |
| B6_relay1 | OP2 | B5_deer OP1 | -0.2pt | [-1.0, +0.7] | 1.000 | 4 / 5 | 0.85 |
| B7_va_gate | OP1 | B0_always_think OP1 | +0.0pt | [-0.7, +0.7] | 1.000 | 3 / 3 | 0.82 |
| B7_va_gate | OP1 | B3_budget OP1 | +0.5pt | [-0.5, +1.5] | 0.607 | 9 / 6 | 1.28 |
| B7_va_gate | OP1 | B4_s2f OP1 | +4.0pt | [+1.3, +6.6] | 0.014 | 56 / 32 | 6.47 |
| B7_va_gate | OP1 | B5_deer OP1 | +0.5pt | [-0.3, +1.4] | 0.549 | 7 / 4 | 1.27 |
| B7_va_gate | OP2 | B0_always_think OP1 | -1.9pt | [-3.5, -0.2] | 0.099 | 13 / 24 | 0.50 |
| B7_va_gate | OP2 | B3_budget OP1 | -1.3pt | [-3.2, +0.5] | 0.280 | 17 / 25 | 0.78 |
| B7_va_gate | OP2 | B4_s2f OP1 | +2.2pt | [-0.2, +4.5] | 0.160 | 43 / 30 | 3.91 |
| B7_va_gate | OP2 | B5_deer OP1 | -1.3pt | [-3.0, +0.2] | 0.215 | 12 / 20 | 0.77 |
| B8_hybrid | OP1 | B0_always_think OP1 | -0.3pt | [-1.3, +0.7] | 0.791 | 6 / 8 | 0.59 |
| B8_hybrid | OP1 | B3_budget OP1 | +0.2pt | [-1.0, +1.3] | 1.000 | 10 / 9 | 0.92 |
| B8_hybrid | OP1 | B4_s2f OP1 | +3.7pt | [+1.2, +6.2] | 0.018 | 51 / 29 | 4.66 |
| B8_hybrid | OP1 | B5_deer OP1 | +0.2pt | [-0.3, +0.7] | 1.000 | 2 / 1 | 0.91 |
| B8_hybrid | OP2 | B0_always_think OP1 | -3.2pt | [-5.1, -1.3] | 0.008 | 14 / 33 | 0.27 |
| B8_hybrid | OP2 | B3_budget OP1 | -2.7pt | [-4.7, -0.7] | 0.033 | 17 / 33 | 0.42 |
| B8_hybrid | OP2 | B4_s2f OP1 | +0.8pt | [-1.2, +2.9] | 0.597 | 31 / 26 | 2.13 |
| B8_hybrid | OP2 | B5_deer OP1 | -2.7pt | [-4.4, -1.0] | 0.014 | 11 / 27 | 0.42 |
| EGEE | OP1 | B0_always_think OP1 | -2.0pt | [-3.7, -0.3] | 0.073 | 13 / 25 | 0.36 |
| EGEE | OP1 | B3_budget OP1 | -1.5pt | [-3.4, +0.2] | 0.200 | 15 / 24 | 0.56 |
| EGEE | OP1 | B4_s2f OP1 | +2.0pt | [-0.3, +4.4] | 0.195 | 42 / 30 | 2.82 |
| EGEE | OP1 | B5_deer OP1 | -1.5pt | [-3.0, -0.2] | 0.136 | 10 / 19 | 0.55 |
| EGEE | OP2 | B0_always_think OP1 | -2.0pt | [-3.7, -0.3] | 0.073 | 13 / 25 | 0.36 |
| EGEE | OP2 | B3_budget OP1 | -1.5pt | [-3.4, +0.2] | 0.200 | 15 / 24 | 0.56 |
| EGEE | OP2 | B4_s2f OP1 | +2.0pt | [-0.3, +4.4] | 0.195 | 42 / 30 | 2.82 |
| EGEE | OP2 | B5_deer OP1 | -1.5pt | [-3.0, -0.2] | 0.136 | 10 / 19 | 0.55 |
| EGEE_zero_tune | OP1 | B0_always_think OP1 | -2.5pt | [-4.2, -0.8] | 0.017 | 10 / 25 | 0.26 |
| EGEE_zero_tune | OP1 | B3_budget OP1 | -2.0pt | [-3.9, -0.3] | 0.073 | 13 / 25 | 0.41 |
| EGEE_zero_tune | OP1 | B4_s2f OP1 | +1.5pt | [-0.8, +3.9] | 0.336 | 39 / 30 | 2.08 |
| EGEE_zero_tune | OP1 | B5_deer OP1 | -2.0pt | [-3.4, -0.7] | 0.029 | 7 / 19 | 0.41 |
| EGEE_zero_tune | OP2 | B0_always_think OP1 | -2.5pt | [-4.2, -0.8] | 0.017 | 10 / 25 | 0.26 |
| EGEE_zero_tune | OP2 | B3_budget OP1 | -2.0pt | [-3.9, -0.3] | 0.073 | 13 / 25 | 0.41 |
| EGEE_zero_tune | OP2 | B4_s2f OP1 | +1.5pt | [-0.8, +3.9] | 0.336 | 39 / 30 | 2.08 |
| EGEE_zero_tune | OP2 | B5_deer OP1 | -2.0pt | [-3.4, -0.7] | 0.029 | 7 / 19 | 0.41 |
| A3_no_evidence_check | OP1 | B0_always_think OP1 | -1.0pt | [-2.2, +0.0] | 0.210 | 5 / 11 | 0.40 |
| A3_no_evidence_check | OP1 | B3_budget OP1 | -0.5pt | [-1.7, +0.7] | 0.648 | 8 / 11 | 0.63 |
| A3_no_evidence_check | OP1 | B4_s2f OP1 | +3.0pt | [+0.7, +5.4] | 0.044 | 45 / 27 | 3.19 |
| A3_no_evidence_check | OP1 | B5_deer OP1 | -0.5pt | [-1.5, +0.3] | 0.549 | 4 / 7 | 0.62 |
| A3_no_evidence_check | OP2 | B0_always_think OP1 | -1.0pt | [-2.2, +0.0] | 0.210 | 5 / 11 | 0.40 |
| A3_no_evidence_check | OP2 | B3_budget OP1 | -0.5pt | [-1.7, +0.7] | 0.648 | 8 / 11 | 0.63 |
| A3_no_evidence_check | OP2 | B4_s2f OP1 | +3.0pt | [+0.7, +5.4] | 0.044 | 45 / 27 | 3.19 |
| A3_no_evidence_check | OP2 | B5_deer OP1 | -0.5pt | [-1.5, +0.3] | 0.549 | 4 / 7 | 0.62 |
| A5_conf_revert | OP1 | B0_always_think OP1 | -2.9pt | [-4.7, -1.2] | 0.014 | 13 / 30 | 0.41 |
| A5_conf_revert | OP1 | B3_budget OP1 | -2.4pt | [-4.2, -0.5] | 0.054 | 16 / 30 | 0.64 |
| A5_conf_revert | OP1 | B4_s2f OP1 | +1.2pt | [-1.0, +3.4] | 0.464 | 37 / 30 | 3.25 |
| A5_conf_revert | OP1 | B5_deer OP1 | -2.4pt | [-4.0, -0.8] | 0.024 | 10 / 24 | 0.64 |
| A5_conf_revert | OP2 | B0_always_think OP1 | -2.9pt | [-4.7, -1.2] | 0.014 | 13 / 30 | 0.41 |
| A5_conf_revert | OP2 | B3_budget OP1 | -2.4pt | [-4.2, -0.5] | 0.054 | 16 / 30 | 0.64 |
| A5_conf_revert | OP2 | B4_s2f OP1 | +1.2pt | [-1.0, +3.4] | 0.464 | 37 / 30 | 3.25 |
| A5_conf_revert | OP2 | B5_deer OP1 | -2.4pt | [-4.0, -0.8] | 0.024 | 10 / 24 | 0.64 |
| A6_blank_prior | OP1 | B0_always_think OP1 | -1.9pt | [-3.4, -0.5] | 0.052 | 8 / 19 | 0.35 |
| A6_blank_prior | OP1 | B3_budget OP1 | -1.3pt | [-2.9, +0.2] | 0.200 | 11 / 19 | 0.54 |
| A6_blank_prior | OP1 | B4_s2f OP1 | +2.2pt | [-0.2, +4.5] | 0.165 | 44 / 31 | 2.73 |
| A6_blank_prior | OP1 | B5_deer OP1 | -1.3pt | [-2.5, -0.2] | 0.096 | 5 / 13 | 0.53 |
| A6_blank_prior | OP2 | B0_always_think OP1 | -1.9pt | [-3.4, -0.5] | 0.052 | 8 / 19 | 0.35 |
| A6_blank_prior | OP2 | B3_budget OP1 | -1.3pt | [-2.9, +0.2] | 0.200 | 11 / 19 | 0.54 |
| A6_blank_prior | OP2 | B4_s2f OP1 | +2.2pt | [-0.2, +4.5] | 0.165 | 44 / 31 | 2.73 |
| A6_blank_prior | OP2 | B5_deer OP1 | -1.3pt | [-2.5, -0.2] | 0.096 | 5 / 13 | 0.53 |

### mmvu (n=300; dev columns are all-dev numbers)

| policy | OP | test acc | test tokens | probes | dev acc | dev tokens |
|---|---|---|---|---|---|---|
| B0_always_think | OP1 | 65.0% | 1037 | 1.00 | 64.0% | 1054 |
| B1_no_think (OP1 not met on dev) | OP1 | 54.0% | 0 | 1.00 | 60.0% | 0 |
| B1_no_think | OP2 | 54.0% | 0 | 1.00 | 60.0% | 0 |
| B3_budget (OP1 not met on dev) | OP1 | 64.0% | 618 | 1.00 | 63.0% | 557 |
| B3_budget | OP2 | 64.0% | 618 | 1.00 | 63.0% | 557 |
| B4_s2f (OP1 not met on dev) | OP1 | 56.0% | 130 | 1.00 | 61.5% | 105 |
| B4_s2f | OP2 | 56.0% | 130 | 1.00 | 61.5% | 105 |
| B5_deer | OP1 | 64.7% | 647 | 4.14 | 64.0% | 673 |
| B5_deer | OP2 | 61.7% | 364 | 2.58 | 63.0% | 339 |
| B6_relay1 (OP1 not met on dev) | OP1 | 64.7% | 643 | 3.71 | 63.0% | 680 |
| B6_relay1 | OP2 | 64.0% | 521 | 3.13 | 62.0% | 566 |
| B7_va_gate | OP1 | 64.3% | 867 | 1.69 | 63.5% | 843 |
| B7_va_gate | OP2 | 61.3% | 554 | 1.38 | 62.5% | 498 |
| B8_hybrid (OP1 not met on dev) | OP1 | 64.7% | 589 | 4.75 | 63.0% | 628 |
| B8_hybrid | OP2 | 60.7% | 280 | 2.96 | 62.5% | 251 |
| EGEE (OP1 not met on dev) | OP1 | 61.0% | 362 | 2.92 | 62.5% | 317 |
| EGEE | OP2 | 61.0% | 362 | 2.92 | 62.5% | 317 |
| EGEE_zero_tune (OP1 not met on dev) | OP1 | 61.3% | 294 | 5.63 | 61.5% | 240 |
| EGEE_zero_tune | OP2 | 61.3% | 294 | 5.63 | 61.5% | 240 |
| A3_no_evidence_check (OP1 not met on dev) | OP1 | 63.3% | 408 | 7.04 | 61.0% | 380 |
| A3_no_evidence_check | OP2 | 63.3% | 408 | 7.04 | 61.0% | 380 |
| A5_conf_revert (OP1 not met on dev) | OP1 | 60.0% | 418 | 7.25 | 62.5% | 399 |
| A5_conf_revert | OP2 | 60.0% | 418 | 7.25 | 62.5% | 399 |
| A6_blank_prior (OP1 not met on dev) | OP1 | 61.3% | 358 | 6.73 | 60.0% | 350 |
| A6_blank_prior | OP2 | 61.3% | 358 | 6.73 | 60.0% | 350 |

### mvbench (n=294; dev columns are all-dev numbers)

| policy | OP | test acc | test tokens | probes | dev acc | dev tokens |
|---|---|---|---|---|---|---|
| B0_always_think | OP1 | 62.9% | 519 | 1.00 | 64.0% | 1054 |
| B1_no_think (OP1 not met on dev) | OP1 | 60.5% | 0 | 1.00 | 60.0% | 0 |
| B1_no_think | OP2 | 60.5% | 0 | 1.00 | 60.0% | 0 |
| B3_budget (OP1 not met on dev) | OP1 | 62.9% | 376 | 1.00 | 63.0% | 557 |
| B3_budget | OP2 | 62.9% | 376 | 1.00 | 63.0% | 557 |
| B4_s2f (OP1 not met on dev) | OP1 | 63.9% | 67 | 1.00 | 61.5% | 105 |
| B4_s2f | OP2 | 63.9% | 67 | 1.00 | 61.5% | 105 |
| B5_deer | OP1 | 62.2% | 360 | 3.74 | 64.0% | 673 |
| B5_deer | OP2 | 60.9% | 186 | 2.06 | 63.0% | 339 |
| B6_relay1 (OP1 not met on dev) | OP1 | 62.9% | 405 | 2.66 | 63.0% | 680 |
| B6_relay1 | OP2 | 62.6% | 335 | 2.34 | 62.0% | 566 |
| B7_va_gate | OP1 | 63.6% | 408 | 1.65 | 63.5% | 843 |
| B7_va_gate | OP2 | 62.9% | 216 | 1.29 | 62.5% | 498 |
| B8_hybrid (OP1 not met on dev) | OP1 | 62.6% | 329 | 4.32 | 63.0% | 628 |
| B8_hybrid | OP2 | 60.9% | 141 | 2.45 | 62.5% | 251 |
| EGEE (OP1 not met on dev) | OP1 | 62.9% | 194 | 2.21 | 62.5% | 317 |
| EGEE | OP2 | 62.9% | 194 | 2.21 | 62.5% | 317 |
| EGEE_zero_tune (OP1 not met on dev) | OP1 | 61.6% | 115 | 3.52 | 61.5% | 240 |
| EGEE_zero_tune | OP2 | 61.6% | 115 | 3.52 | 61.5% | 240 |
| A3_no_evidence_check (OP1 not met on dev) | OP1 | 62.6% | 221 | 5.88 | 61.0% | 380 |
| A3_no_evidence_check | OP2 | 62.6% | 221 | 5.88 | 61.0% | 380 |
| A5_conf_revert (OP1 not met on dev) | OP1 | 62.2% | 222 | 5.94 | 62.5% | 399 |
| A5_conf_revert | OP2 | 62.2% | 222 | 5.94 | 62.5% | 399 |
| A6_blank_prior (OP1 not met on dev) | OP1 | 62.9% | 180 | 5.33 | 60.0% | 350 |
| A6_blank_prior | OP2 | 62.9% | 180 | 5.33 | 60.0% | 350 |

### Oracles on test (reference only)

| oracle | acc | tokens |
|---|---|---|
| O_exit | 64.0% | 221 |
| O_correct | 73.2% | 274 |
| O_revert | 69.9% | 781 |
