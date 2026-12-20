# Frozen operating points on test — Qwen/Qwen3-VL-8B-Thinking

test items with trajectories+probes: 594 of 600; frozen at 2026-12-12T12:59:47 (dev n=200, ids sha1 66a17ea220…)

### All test items

| policy | OP | test acc | test tokens | probes | dev acc | dev tokens |
|---|---|---|---|---|---|---|
| B0_always_think | OP1 | 68.2% | 529 | 1.00 | 71.5% | 596 |
| B1_no_think (OP1 not met on dev) | OP1 | 67.2% | 0 | 1.00 | 70.5% | 0 |
| B1_no_think | OP2 | 67.2% | 0 | 1.00 | 70.5% | 0 |
| B3_budget | OP1 | 68.0% | 193 | 1.00 | 72.5% | 193 |
| B3_budget | OP2 | 68.0% | 193 | 1.00 | 72.5% | 193 |
| B4_s2f | OP1 | 65.3% | 137 | 1.00 | 71.5% | 146 |
| B4_s2f | OP2 | 65.3% | 137 | 1.00 | 71.5% | 146 |
| B5_deer | OP1 | 66.8% | 248 | 1.78 | 71.5% | 259 |
| B5_deer | OP2 | 68.0% | 312 | 2.21 | 72.0% | 324 |
| B6_relay1 | OP1 | 67.8% | 283 | 2.19 | 72.5% | 270 |
| B6_relay1 | OP2 | 67.8% | 283 | 2.19 | 72.5% | 270 |
| B7_va_gate | OP1 | 66.8% | 263 | 1.30 | 71.0% | 258 |
| B7_va_gate | OP2 | 66.8% | 263 | 1.30 | 71.0% | 258 |
| B8_hybrid | OP1 | 66.3% | 150 | 2.09 | 71.0% | 156 |
| B8_hybrid | OP2 | 67.8% | 227 | 2.60 | 72.0% | 206 |
| EGEE | OP1 | 67.3% | 130 | 2.52 | 72.5% | 128 |
| EGEE | OP2 | 67.5% | 137 | 2.60 | 73.0% | 142 |
| EGEE_zero_tune | OP1 | 66.3% | 202 | 2.86 | 71.0% | 201 |
| EGEE_zero_tune | OP2 | 67.5% | 258 | 3.57 | 72.0% | 227 |
| A3_no_evidence_check | OP1 | 67.3% | 275 | 3.52 | 71.5% | 284 |
| A3_no_evidence_check | OP2 | 68.4% | 317 | 4.06 | 72.0% | 305 |
| A5_conf_revert | OP1 | 66.2% | 286 | 3.60 | 71.0% | 286 |
| A5_conf_revert | OP2 | 66.7% | 326 | 4.13 | 71.5% | 306 |
| A6_blank_prior | OP1 | 66.8% | 211 | 3.02 | 71.0% | 198 |
| A6_blank_prior | OP2 | 67.7% | 251 | 3.53 | 71.5% | 216 |

### Paired comparisons (row policy minus reference), all test items

| policy | OP | vs | acc diff | 90% CI | McNemar p | only row correct / only ref correct | token ratio |
|---|---|---|---|---|---|---|---|
| B0_always_think | OP1 | B3_budget OP1 | +0.2pt | [-1.3, +1.7] | 1.000 | 16 / 15 | 2.74 |
| B0_always_think | OP1 | B4_s2f OP1 | +2.9pt | [+0.8, +4.7] | 0.014 | 30 / 13 | 3.85 |
| B0_always_think | OP1 | B5_deer OP1 | +1.3pt | [+0.2, +2.5] | 0.096 | 13 / 5 | 2.13 |
| B1_no_think | OP1 | B0_always_think OP1 | -1.0pt | [-3.5, +1.5] | 0.572 | 36 / 42 | 0.00 |
| B1_no_think | OP1 | B3_budget OP1 | -0.8pt | [-2.9, +1.2] | 0.597 | 26 / 31 | 0.00 |
| B1_no_think | OP1 | B4_s2f OP1 | +1.9pt | [-0.2, +4.0] | 0.200 | 36 / 25 | 0.00 |
| B1_no_think | OP1 | B5_deer OP1 | +0.3pt | [-2.0, +2.7] | 0.906 | 37 / 35 | 0.00 |
| B1_no_think | OP2 | B0_always_think OP1 | -1.0pt | [-3.5, +1.5] | 0.572 | 36 / 42 | 0.00 |
| B1_no_think | OP2 | B3_budget OP1 | -0.8pt | [-2.9, +1.2] | 0.597 | 26 / 31 | 0.00 |
| B1_no_think | OP2 | B4_s2f OP1 | +1.9pt | [-0.2, +4.0] | 0.200 | 36 / 25 | 0.00 |
| B1_no_think | OP2 | B5_deer OP1 | +0.3pt | [-2.0, +2.7] | 0.906 | 37 / 35 | 0.00 |
| B3_budget | OP1 | B0_always_think OP1 | -0.2pt | [-1.7, +1.3] | 1.000 | 15 / 16 | 0.36 |
| B3_budget | OP1 | B4_s2f OP1 | +2.7pt | [+1.2, +4.2] | 0.004 | 22 / 6 | 1.41 |
| B3_budget | OP1 | B5_deer OP1 | +1.2pt | [-0.2, +2.5] | 0.230 | 16 / 9 | 0.78 |
| B3_budget | OP2 | B0_always_think OP1 | -0.2pt | [-1.7, +1.3] | 1.000 | 15 / 16 | 0.36 |
| B3_budget | OP2 | B4_s2f OP1 | +2.7pt | [+1.2, +4.2] | 0.004 | 22 / 6 | 1.41 |
| B3_budget | OP2 | B5_deer OP1 | +1.2pt | [-0.2, +2.5] | 0.230 | 16 / 9 | 0.78 |
| B4_s2f | OP1 | B0_always_think OP1 | -2.9pt | [-4.7, -0.8] | 0.014 | 13 / 30 | 0.26 |
| B4_s2f | OP1 | B3_budget OP1 | -2.7pt | [-4.2, -1.2] | 0.004 | 6 / 22 | 0.71 |
| B4_s2f | OP1 | B5_deer OP1 | -1.5pt | [-3.0, +0.0] | 0.122 | 9 / 18 | 0.55 |
| B4_s2f | OP2 | B0_always_think OP1 | -2.9pt | [-4.7, -0.8] | 0.014 | 13 / 30 | 0.26 |
| B4_s2f | OP2 | B3_budget OP1 | -2.7pt | [-4.2, -1.2] | 0.004 | 6 / 22 | 0.71 |
| B4_s2f | OP2 | B5_deer OP1 | -1.5pt | [-3.0, +0.0] | 0.122 | 9 / 18 | 0.55 |
| B5_deer | OP1 | B0_always_think OP1 | -1.3pt | [-2.5, -0.2] | 0.096 | 5 / 13 | 0.47 |
| B5_deer | OP1 | B3_budget OP1 | -1.2pt | [-2.5, +0.2] | 0.230 | 9 / 16 | 1.29 |
| B5_deer | OP1 | B4_s2f OP1 | +1.5pt | [+0.0, +3.0] | 0.122 | 18 / 9 | 1.81 |
| B5_deer | OP2 | B0_always_think OP1 | -0.2pt | [-1.0, +0.7] | 1.000 | 4 / 5 | 0.59 |
| B5_deer | OP2 | B3_budget OP1 | +0.0pt | [-1.3, +1.3] | 1.000 | 13 / 13 | 1.61 |
| B5_deer | OP2 | B4_s2f OP1 | +2.7pt | [+1.0, +4.4] | 0.011 | 26 / 10 | 2.27 |
| B6_relay1 | OP1 | B0_always_think OP1 | -0.3pt | [-1.3, +0.7] | 0.774 | 5 / 7 | 0.53 |
| B6_relay1 | OP1 | B3_budget OP1 | -0.2pt | [-1.3, +1.2] | 1.000 | 10 / 11 | 1.47 |
| B6_relay1 | OP1 | B4_s2f OP1 | +2.5pt | [+0.8, +4.0] | 0.011 | 23 / 8 | 2.06 |
| B6_relay1 | OP1 | B5_deer OP1 | +1.0pt | [+0.2, +2.0] | 0.146 | 9 / 3 | 1.14 |
| B6_relay1 | OP2 | B0_always_think OP1 | -0.3pt | [-1.3, +0.7] | 0.774 | 5 / 7 | 0.53 |
| B6_relay1 | OP2 | B3_budget OP1 | -0.2pt | [-1.3, +1.2] | 1.000 | 10 / 11 | 1.47 |
| B6_relay1 | OP2 | B4_s2f OP1 | +2.5pt | [+0.8, +4.0] | 0.011 | 23 / 8 | 2.06 |
| B6_relay1 | OP2 | B5_deer OP1 | +1.0pt | [+0.2, +2.0] | 0.146 | 9 / 3 | 1.14 |
| B7_va_gate | OP1 | B0_always_think OP1 | -1.3pt | [-2.7, +0.0] | 0.152 | 8 / 16 | 0.50 |
| B7_va_gate | OP1 | B3_budget OP1 | -1.2pt | [-2.7, +0.3] | 0.296 | 13 / 20 | 1.36 |
| B7_va_gate | OP1 | B4_s2f OP1 | +1.5pt | [-0.2, +3.2] | 0.175 | 22 / 13 | 1.91 |
| B7_va_gate | OP1 | B5_deer OP1 | +0.0pt | [-1.5, +1.3] | 1.000 | 13 / 13 | 1.06 |
| B7_va_gate | OP2 | B0_always_think OP1 | -1.3pt | [-2.7, +0.0] | 0.152 | 8 / 16 | 0.50 |
| B7_va_gate | OP2 | B3_budget OP1 | -1.2pt | [-2.7, +0.3] | 0.296 | 13 / 20 | 1.36 |
| B7_va_gate | OP2 | B4_s2f OP1 | +1.5pt | [-0.2, +3.2] | 0.175 | 22 / 13 | 1.91 |
| B7_va_gate | OP2 | B5_deer OP1 | +0.0pt | [-1.5, +1.3] | 1.000 | 13 / 13 | 1.06 |
| B8_hybrid | OP1 | B0_always_think OP1 | -1.9pt | [-3.2, -0.5] | 0.043 | 7 / 18 | 0.28 |
| B8_hybrid | OP1 | B3_budget OP1 | -1.7pt | [-3.2, -0.3] | 0.087 | 9 / 19 | 0.78 |
| B8_hybrid | OP1 | B4_s2f OP1 | +1.0pt | [-0.5, +2.5] | 0.345 | 17 / 11 | 1.09 |
| B8_hybrid | OP1 | B5_deer OP1 | -0.5pt | [-1.3, +0.3] | 0.508 | 3 / 6 | 0.60 |
| B8_hybrid | OP2 | B0_always_think OP1 | -0.3pt | [-1.3, +0.7] | 0.791 | 6 / 8 | 0.43 |
| B8_hybrid | OP2 | B3_budget OP1 | -0.2pt | [-1.7, +1.3] | 1.000 | 14 / 15 | 1.18 |
| B8_hybrid | OP2 | B4_s2f OP1 | +2.5pt | [+0.8, +4.2] | 0.020 | 26 / 11 | 1.65 |
| B8_hybrid | OP2 | B5_deer OP1 | +1.0pt | [+0.0, +2.0] | 0.180 | 10 / 4 | 0.91 |
| EGEE | OP1 | B0_always_think OP1 | -0.8pt | [-2.4, +0.5] | 0.442 | 11 / 16 | 0.24 |
| EGEE | OP1 | B3_budget OP1 | -0.7pt | [-2.2, +0.7] | 0.557 | 11 / 15 | 0.67 |
| EGEE | OP1 | B4_s2f OP1 | +2.0pt | [+0.3, +3.5] | 0.050 | 22 / 10 | 0.94 |
| EGEE | OP1 | B5_deer OP1 | +0.5pt | [-0.8, +1.7] | 0.690 | 14 / 11 | 0.52 |
| EGEE | OP2 | B0_always_think OP1 | -0.7pt | [-2.0, +0.7] | 0.541 | 10 / 14 | 0.26 |
| EGEE | OP2 | B3_budget OP1 | -0.5pt | [-2.0, +0.8] | 0.701 | 12 / 15 | 0.71 |
| EGEE | OP2 | B4_s2f OP1 | +2.2pt | [+0.5, +3.9] | 0.035 | 23 / 10 | 1.00 |
| EGEE | OP2 | B5_deer OP1 | +0.7pt | [-0.7, +1.9] | 0.523 | 13 / 9 | 0.55 |
| EGEE_zero_tune | OP1 | B0_always_think OP1 | -1.9pt | [-3.2, -0.5] | 0.027 | 5 / 16 | 0.38 |
| EGEE_zero_tune | OP1 | B3_budget OP1 | -1.7pt | [-3.0, -0.3] | 0.076 | 8 / 18 | 1.05 |
| EGEE_zero_tune | OP1 | B4_s2f OP1 | +1.0pt | [-0.5, +2.5] | 0.345 | 17 / 11 | 1.47 |
| EGEE_zero_tune | OP1 | B5_deer OP1 | -0.5pt | [-1.5, +0.5] | 0.581 | 5 / 8 | 0.81 |
| EGEE_zero_tune | OP2 | B0_always_think OP1 | -0.7pt | [-1.9, +0.3] | 0.424 | 5 / 9 | 0.49 |
| EGEE_zero_tune | OP2 | B3_budget OP1 | -0.5pt | [-1.9, +0.8] | 0.701 | 12 / 15 | 1.34 |
| EGEE_zero_tune | OP2 | B4_s2f OP1 | +2.2pt | [+0.5, +3.9] | 0.041 | 24 / 11 | 1.88 |
| EGEE_zero_tune | OP2 | B5_deer OP1 | +0.7pt | [-0.5, +1.9] | 0.481 | 11 / 7 | 1.04 |
| A3_no_evidence_check | OP1 | B0_always_think OP1 | -0.8pt | [-1.9, +0.2] | 0.267 | 4 / 9 | 0.52 |
| A3_no_evidence_check | OP1 | B3_budget OP1 | -0.7pt | [-1.9, +0.5] | 0.523 | 9 / 13 | 1.43 |
| A3_no_evidence_check | OP1 | B4_s2f OP1 | +2.0pt | [+0.5, +3.5] | 0.050 | 22 / 10 | 2.00 |
| A3_no_evidence_check | OP1 | B5_deer OP1 | +0.5pt | [+0.0, +1.2] | 0.375 | 4 / 1 | 1.11 |
| A3_no_evidence_check | OP2 | B0_always_think OP1 | +0.2pt | [-0.5, +0.8] | 1.000 | 4 / 3 | 0.60 |
| A3_no_evidence_check | OP2 | B3_budget OP1 | +0.3pt | [-1.0, +1.7] | 0.845 | 14 / 12 | 1.64 |
| A3_no_evidence_check | OP2 | B4_s2f OP1 | +3.0pt | [+1.2, +4.7] | 0.005 | 28 / 10 | 2.31 |
| A3_no_evidence_check | OP2 | B5_deer OP1 | +1.5pt | [+0.7, +2.5] | 0.012 | 10 / 1 | 1.28 |
| A5_conf_revert | OP1 | B0_always_think OP1 | -2.0pt | [-3.5, -0.7] | 0.036 | 8 / 20 | 0.54 |
| A5_conf_revert | OP1 | B3_budget OP1 | -1.9pt | [-3.4, -0.3] | 0.080 | 11 / 22 | 1.48 |
| A5_conf_revert | OP1 | B4_s2f OP1 | +0.8pt | [-0.8, +2.5] | 0.487 | 19 / 14 | 2.08 |
| A5_conf_revert | OP1 | B5_deer OP1 | -0.7pt | [-2.0, +0.5] | 0.523 | 9 / 13 | 1.15 |
| A5_conf_revert | OP2 | B0_always_think OP1 | -1.5pt | [-3.0, -0.2] | 0.108 | 8 / 17 | 0.62 |
| A5_conf_revert | OP2 | B3_budget OP1 | -1.3pt | [-3.0, +0.2] | 0.229 | 13 / 21 | 1.69 |
| A5_conf_revert | OP2 | B4_s2f OP1 | +1.3pt | [-0.3, +3.0] | 0.243 | 22 / 14 | 2.38 |
| A5_conf_revert | OP2 | B5_deer OP1 | -0.2pt | [-1.7, +1.2] | 1.000 | 12 / 13 | 1.31 |
| A6_blank_prior | OP1 | B0_always_think OP1 | -1.3pt | [-2.7, -0.2] | 0.115 | 6 / 14 | 0.40 |
| A6_blank_prior | OP1 | B3_budget OP1 | -1.2pt | [-2.5, +0.2] | 0.230 | 9 / 16 | 1.09 |
| A6_blank_prior | OP1 | B4_s2f OP1 | +1.5pt | [+0.0, +3.0] | 0.136 | 19 / 10 | 1.54 |
| A6_blank_prior | OP1 | B5_deer OP1 | +0.0pt | [-1.0, +1.0] | 1.000 | 7 / 7 | 0.85 |
| A6_blank_prior | OP2 | B0_always_think OP1 | -0.5pt | [-1.7, +0.5] | 0.607 | 6 / 9 | 0.47 |
| A6_blank_prior | OP2 | B3_budget OP1 | -0.3pt | [-1.9, +1.0] | 0.851 | 13 / 15 | 1.30 |
| A6_blank_prior | OP2 | B4_s2f OP1 | +2.4pt | [+0.7, +4.0] | 0.024 | 24 / 10 | 1.82 |
| A6_blank_prior | OP2 | B5_deer OP1 | +0.8pt | [-0.3, +2.0] | 0.359 | 12 / 7 | 1.01 |

### mmvu (n=300; dev columns are all-dev numbers)

| policy | OP | test acc | test tokens | probes | dev acc | dev tokens |
|---|---|---|---|---|---|---|
| B0_always_think | OP1 | 69.0% | 647 | 1.00 | 71.5% | 596 |
| B1_no_think (OP1 not met on dev) | OP1 | 67.0% | 0 | 1.00 | 70.5% | 0 |
| B1_no_think | OP2 | 67.0% | 0 | 1.00 | 70.5% | 0 |
| B3_budget | OP1 | 68.3% | 225 | 1.00 | 72.5% | 193 |
| B3_budget | OP2 | 68.3% | 225 | 1.00 | 72.5% | 193 |
| B4_s2f | OP1 | 65.0% | 189 | 1.00 | 71.5% | 146 |
| B4_s2f | OP2 | 65.0% | 189 | 1.00 | 71.5% | 146 |
| B5_deer | OP1 | 68.7% | 331 | 1.85 | 71.5% | 259 |
| B5_deer | OP2 | 69.7% | 380 | 2.22 | 72.0% | 324 |
| B6_relay1 | OP1 | 68.0% | 348 | 2.49 | 72.5% | 270 |
| B6_relay1 | OP2 | 68.0% | 348 | 2.49 | 72.5% | 270 |
| B7_va_gate | OP1 | 67.3% | 328 | 1.33 | 71.0% | 258 |
| B7_va_gate | OP2 | 67.3% | 328 | 1.33 | 71.0% | 258 |
| B8_hybrid | OP1 | 67.3% | 197 | 2.15 | 71.0% | 156 |
| B8_hybrid | OP2 | 69.3% | 265 | 2.61 | 72.0% | 206 |
| EGEE | OP1 | 67.3% | 153 | 2.85 | 72.5% | 128 |
| EGEE | OP2 | 67.7% | 159 | 2.95 | 73.0% | 142 |
| EGEE_zero_tune | OP1 | 66.7% | 293 | 3.07 | 71.0% | 201 |
| EGEE_zero_tune | OP2 | 68.0% | 351 | 3.57 | 72.0% | 227 |
| A3_no_evidence_check | OP1 | 68.7% | 378 | 3.60 | 71.5% | 284 |
| A3_no_evidence_check | OP2 | 69.7% | 415 | 3.93 | 72.0% | 305 |
| A5_conf_revert | OP1 | 67.0% | 392 | 3.70 | 71.0% | 286 |
| A5_conf_revert | OP2 | 67.3% | 426 | 4.01 | 71.5% | 306 |
| A6_blank_prior | OP1 | 67.7% | 304 | 3.22 | 71.0% | 198 |
| A6_blank_prior | OP2 | 68.3% | 337 | 3.51 | 71.5% | 216 |

### mvbench (n=294; dev columns are all-dev numbers)

| policy | OP | test acc | test tokens | probes | dev acc | dev tokens |
|---|---|---|---|---|---|---|
| B0_always_think | OP1 | 67.3% | 410 | 1.00 | 71.5% | 596 |
| B1_no_think (OP1 not met on dev) | OP1 | 67.3% | 0 | 1.00 | 70.5% | 0 |
| B1_no_think | OP2 | 67.3% | 0 | 1.00 | 70.5% | 0 |
| B3_budget | OP1 | 67.7% | 160 | 1.00 | 72.5% | 193 |
| B3_budget | OP2 | 67.7% | 160 | 1.00 | 72.5% | 193 |
| B4_s2f | OP1 | 65.6% | 85 | 1.00 | 71.5% | 146 |
| B4_s2f | OP2 | 65.6% | 85 | 1.00 | 71.5% | 146 |
| B5_deer | OP1 | 65.0% | 164 | 1.71 | 71.5% | 259 |
| B5_deer | OP2 | 66.3% | 242 | 2.20 | 72.0% | 324 |
| B6_relay1 | OP1 | 67.7% | 217 | 1.87 | 72.5% | 270 |
| B6_relay1 | OP2 | 67.7% | 217 | 1.87 | 72.5% | 270 |
| B7_va_gate | OP1 | 66.3% | 196 | 1.27 | 71.0% | 258 |
| B7_va_gate | OP2 | 66.3% | 196 | 1.27 | 71.0% | 258 |
| B8_hybrid | OP1 | 65.3% | 102 | 2.02 | 71.0% | 156 |
| B8_hybrid | OP2 | 66.3% | 189 | 2.59 | 72.0% | 206 |
| EGEE | OP1 | 67.3% | 106 | 2.18 | 72.5% | 128 |
| EGEE | OP2 | 67.3% | 115 | 2.25 | 73.0% | 142 |
| EGEE_zero_tune | OP1 | 66.0% | 109 | 2.65 | 71.0% | 201 |
| EGEE_zero_tune | OP2 | 67.0% | 163 | 3.56 | 72.0% | 227 |
| A3_no_evidence_check | OP1 | 66.0% | 171 | 3.44 | 71.5% | 284 |
| A3_no_evidence_check | OP2 | 67.0% | 217 | 4.19 | 72.0% | 305 |
| A5_conf_revert | OP1 | 65.3% | 179 | 3.50 | 71.0% | 286 |
| A5_conf_revert | OP2 | 66.0% | 225 | 4.25 | 71.5% | 306 |
| A6_blank_prior | OP1 | 66.0% | 117 | 2.82 | 71.0% | 198 |
| A6_blank_prior | OP2 | 67.0% | 163 | 3.56 | 71.5% | 216 |

### Oracles on test (reference only)

| oracle | acc | tokens |
|---|---|---|
| O_exit | 68.2% | 121 |
| O_correct | 76.3% | 200 |
| O_revert | 74.2% | 529 |
