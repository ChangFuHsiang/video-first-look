# V-Map rules on our trajectories — Qwen/Qwen3-VL-8B-Thinking (test_8b_nf4)

items: 594; with early readouts: 594; failed early readouts: 0

## Replay check (stored probe vs re-read, same reasoning prefix)

| cut | n | same top answer | max abs prob diff (median / max) | invalid (argmax not a letter) |
|---|---|---|---|---|
| 0 | 594 | 592 | 0.0000 / 0.0931 | 0 of 594 |
| 8 | 594 | (no stored probe) | — | 0 of 594 |
| 16 | 594 | (no stored probe) | — | 0 of 594 |
| 32 | 593 | (no stored probe) | — | 0 of 593 |
| 64 | 554 | (no stored probe) | — | 0 of 554 |
| 128 | 430 | 427 | 0.0000 / 0.0809 | 0 of 430 |

## Accuracy and cost (reasoning tokens before the answer; probes = answer readouts)

| method | acc | reasoning tokens | probes | stopped early | stopped at 0 |
|---|---|---|---|---|---|
| full reasoning (ours B0) | 68.2% | 529 | 1.00 | 0% | 0% |
| Fixed0 | 67.2% | 0 | 1.00 | 100% | 100% |
| Fixed8 | 66.5% | 8 | 1.00 | 100% | 0% |
| Fixed16 | 66.7% | 16 | 1.00 | 100% | 0% |
| Fixed32 | 66.3% | 32 | 1.00 | 100% | 0% |
| Fixed64 | 65.8% | 63 | 1.00 | 93% | 0% |
| Fixed128 | 67.0% | 116 | 1.00 | 72% | 0% |
| Fixed256 | 68.0% | 193 | 1.00 | 49% | 0% |
| Fixed512 | 67.7% | 286 | 1.00 | 27% | 0% |
| V-MAP margin 0.75 (teammate's frozen point) | 66.8% | 140 | 2.77 | 93% | 64% |
| V-MAP margin 0.5 (post-hoc sensitivity) | 65.8% | 70 | 2.02 | 97% | 76% |
| V-MAP margin 0.9 (post-hoc sensitivity) | 67.2% | 224 | 3.48 | 87% | 53% |
| V-MAP .75, only 0/128/256/512 | 67.2% | 162 | 1.66 | 88% | 64% |
| V-MAP .75, without the 0 readout | 66.8% | 145 | 2.41 | 93% | 0% |
| ours frozen: B0_always_think | 68.2% | 529 | 1.00 |  |  |
| ours frozen: B1_no_think | 67.2% | 0 | 1.00 |  |  |
| ours frozen: B3_budget | 68.0% | 193 | 1.00 |  |  |
| ours frozen: B4_s2f | 65.3% | 137 | 1.00 |  |  |
| ours frozen: B5_deer | 66.8% | 248 | 1.78 |  |  |
| ours frozen: B6_relay1 | 67.8% | 283 | 2.19 |  |  |
| ours frozen: B7_va_gate | 66.8% | 263 | 1.30 |  |  |
| ours frozen: B8_hybrid | 66.3% | 150 | 2.09 |  |  |
| ours frozen: EGEE | 67.3% | 130 | 2.52 |  |  |
| ours frozen: EGEE_zero_tune | 66.3% | 202 | 2.86 |  |  |
| ours frozen: A3_no_evidence_check | 67.3% | 275 | 3.52 |  |  |
| ours frozen: A5_conf_revert | 66.2% | 286 | 3.60 |  |  |
| ours frozen: A6_blank_prior | 66.8% | 211 | 3.02 |  |  |

## Paired comparisons (row minus reference; 90% bootstrap CI; exact McNemar)

| method | vs | acc diff | 90% CI | McNemar p | only row right / only ref right |
|---|---|---|---|---|---|
| V-MAP margin 0.75 (teammate's frozen point) | full reasoning (ours B0) | -1.3pt | [-3.0, +0.2] | 0.229 | 13 / 21 |
| V-MAP margin 0.75 (teammate's frozen point) | Fixed0 | -0.3pt | [-2.2, +1.5] | 0.885 | 23 / 25 |
| V-MAP margin 0.75 (teammate's frozen point) | ours frozen: EGEE | -0.5pt | [-1.5, +0.5] | 0.607 | 6 / 9 |
| V-MAP margin 0.75 (teammate's frozen point) | ours frozen: B3_budget | -1.2pt | [-2.7, +0.2] | 0.248 | 10 / 17 |
| Fixed32 | full reasoning (ours B0) | -1.9pt | [-4.2, +0.5] | 0.235 | 30 / 41 |
| Fixed32 | Fixed0 | -0.8pt | [-2.2, +0.5] | 0.405 | 9 / 14 |
| Fixed32 | ours frozen: EGEE | -1.0pt | [-3.0, +1.0] | 0.497 | 24 / 30 |
| Fixed32 | ours frozen: B3_budget | -1.7pt | [-3.7, +0.3] | 0.220 | 22 / 32 |
| Fixed64 | full reasoning (ours B0) | -2.4pt | [-4.4, -0.2] | 0.081 | 21 / 35 |
| Fixed64 | Fixed0 | -1.3pt | [-3.2, +0.5] | 0.280 | 17 / 25 |
| Fixed64 | ours frozen: EGEE | -1.5pt | [-3.4, +0.3] | 0.211 | 16 / 25 |
| Fixed64 | ours frozen: B3_budget | -2.2pt | [-3.9, -0.5] | 0.047 | 12 / 25 |
| Fixed128 | full reasoning (ours B0) | -1.2pt | [-3.0, +0.5] | 0.360 | 18 / 25 |
| Fixed128 | Fixed0 | -0.2pt | [-2.2, +1.9] | 1.000 | 27 / 28 |
| Fixed128 | ours frozen: EGEE | -0.3pt | [-2.0, +1.3] | 0.871 | 18 / 20 |
| Fixed128 | ours frozen: B3_budget | -1.0pt | [-2.4, +0.3] | 0.286 | 8 / 14 |
| Fixed8 | full reasoning (ours B0) | -1.7pt | [-4.2, +0.7] | 0.302 | 33 / 43 |
| Fixed8 | Fixed0 | -0.7pt | [-1.5, +0.0] | 0.289 | 2 / 6 |
| Fixed8 | ours frozen: EGEE | -0.8pt | [-2.9, +1.2] | 0.590 | 25 / 30 |
| Fixed8 | ours frozen: B3_budget | -1.5pt | [-3.5, +0.5] | 0.281 | 23 / 32 |
| Fixed16 | full reasoning (ours B0) | -1.5pt | [-4.0, +1.0] | 0.368 | 35 / 44 |
| Fixed16 | Fixed0 | -0.5pt | [-1.5, +0.3] | 0.549 | 4 / 7 |
| Fixed16 | ours frozen: EGEE | -0.7pt | [-2.7, +1.5] | 0.694 | 27 / 31 |
| Fixed16 | ours frozen: B3_budget | -1.3pt | [-3.5, +0.7] | 0.350 | 24 / 32 |

### mmvu (n=300)

| method | acc | reasoning tokens |
|---|---|---|
| full reasoning (ours B0) | 69.0% | 647 |
| Fixed0 | 67.0% | 0 |
| Fixed8 | 65.3% | 8 |
| Fixed16 | 65.7% | 16 |
| Fixed32 | 65.0% | 32 |
| Fixed64 | 66.0% | 64 |
| Fixed128 | 67.3% | 125 |
| Fixed256 | 68.3% | 225 |
| Fixed512 | 68.3% | 348 |
| V-MAP margin 0.75 (teammate's frozen point) | 67.0% | 167 |
| V-MAP margin 0.5 (post-hoc sensitivity) | 65.7% | 110 |
| V-MAP margin 0.9 (post-hoc sensitivity) | 67.3% | 258 |
| V-MAP .75, only 0/128/256/512 | 67.3% | 193 |
| V-MAP .75, without the 0 readout | 67.0% | 172 |
| ours frozen: B0_always_think | 69.0% | 647 |
| ours frozen: B1_no_think | 67.0% | 0 |
| ours frozen: B3_budget | 68.3% | 225 |
| ours frozen: B4_s2f | 65.0% | 189 |
| ours frozen: B5_deer | 68.7% | 331 |
| ours frozen: B6_relay1 | 68.0% | 348 |
| ours frozen: B7_va_gate | 67.3% | 328 |
| ours frozen: B8_hybrid | 67.3% | 197 |
| ours frozen: EGEE | 67.3% | 153 |
| ours frozen: EGEE_zero_tune | 66.7% | 293 |
| ours frozen: A3_no_evidence_check | 68.7% | 378 |
| ours frozen: A5_conf_revert | 67.0% | 392 |
| ours frozen: A6_blank_prior | 67.7% | 304 |

### mvbench (n=294)

| method | acc | reasoning tokens |
|---|---|---|
| full reasoning (ours B0) | 67.3% | 410 |
| Fixed0 | 67.3% | 0 |
| Fixed8 | 67.7% | 8 |
| Fixed16 | 67.7% | 16 |
| Fixed32 | 67.7% | 32 |
| Fixed64 | 65.6% | 63 |
| Fixed128 | 66.7% | 107 |
| Fixed256 | 67.7% | 160 |
| Fixed512 | 67.0% | 222 |
| V-MAP margin 0.75 (teammate's frozen point) | 66.7% | 112 |
| V-MAP margin 0.5 (post-hoc sensitivity) | 66.0% | 29 |
| V-MAP margin 0.9 (post-hoc sensitivity) | 67.0% | 190 |
| V-MAP .75, only 0/128/256/512 | 67.0% | 131 |
| V-MAP .75, without the 0 readout | 66.7% | 117 |
| ours frozen: B0_always_think | 67.3% | 410 |
| ours frozen: B1_no_think | 67.3% | 0 |
| ours frozen: B3_budget | 67.7% | 160 |
| ours frozen: B4_s2f | 65.6% | 85 |
| ours frozen: B5_deer | 65.0% | 164 |
| ours frozen: B6_relay1 | 67.7% | 217 |
| ours frozen: B7_va_gate | 66.3% | 196 |
| ours frozen: B8_hybrid | 65.3% | 102 |
| ours frozen: EGEE | 67.3% | 106 |
| ours frozen: EGEE_zero_tune | 66.0% | 109 |
| ours frozen: A3_no_evidence_check | 66.0% | 171 |
| ours frozen: A5_conf_revert | 65.3% | 179 |
| ours frozen: A6_blank_prior | 66.0% | 117 |

## Rescue / ruin against full reasoning (teammate's headroom analysis on our data)

Low margin = 1 − (top-two margin) at the reference readout. 'Video dependence' = JSD between the readouts with and without the video after the same reasoning prefix (at 0: video vs text-only prior). AUROC > .5 means the score is higher for rescue than for ruin.

#### No reasoning: reference = readout at 0 reasoning tokens (items whose reasoning reaches it)

| subset | n | both right | both wrong | rescue (ref wrong, full right) | ruin (ref right, full wrong) | AUROC low margin → ref wrong | → rescue vs all | → rescue vs ruin [90% CI] | video dependence → rescue vs ruin |
|---|---|---|---|---|---|---|---|---|---|
| all | 594 | 363 | 153 | 42 | 36 | 0.786 | 0.764 | 0.381 [0.27, 0.49] | 0.498 |
| mmvu | 300 | 180 | 72 | 27 | 21 | 0.769 | 0.737 | 0.360 [0.22, 0.50] | 0.504 |
| mvbench | 294 | 183 | 81 | 15 | 15 | 0.805 | 0.798 | 0.427 [0.26, 0.62] | 0.564 |

#### Fixed32: reference = readout at 32 reasoning tokens (items whose reasoning reaches it)

| subset | n | both right | both wrong | rescue (ref wrong, full right) | ruin (ref right, full wrong) | AUROC low margin → ref wrong | → rescue vs all | → rescue vs ruin [90% CI] | video dependence → rescue vs ruin |
|---|---|---|---|---|---|---|---|---|---|
| all | 593 | 363 | 159 | 41 | 30 | 0.776 | 0.785 | 0.401 [0.28, 0.52] | 0.478 |
| mmvu | 300 | 181 | 79 | 26 | 14 | 0.794 | 0.758 | 0.431 [0.26, 0.60] | 0.533 |
| mvbench | 293 | 182 | 80 | 15 | 16 | 0.758 | 0.816 | 0.392 [0.20, 0.56] | 0.492 |

## Video dependence along the reasoning, by what reasoning did to the answer

Strata compare the answer without reasoning (readout at 0) with the answer after full reasoning. Dependence = JSD between the readouts with and without the video after the same reasoning prefix (full re-prefill without the video, not a cache mask). Mean over items; — = no readout there.

| subset | stratum | n | at 0 (vs text-only) | at 32 tokens | at 128 tokens | 0–10% of reasoning | 10–25% of reasoning | 25–50% of reasoning | 50–75% of reasoning | 75–100% of reasoning |
|---|---|---|---|---|---|---|---|---|---|---|
| all | both right | 363 | 0.233 | 0.130 | 0.037 | 0.131 | 0.093 | 0.052 | 0.012 | 0.002 |
| all | both wrong | 153 | 0.218 | 0.165 | 0.082 | 0.138 | 0.106 | 0.069 | 0.043 | 0.010 |
| all | rescue | 42 | 0.167 | 0.125 | 0.090 | 0.094 | 0.099 | 0.070 | 0.033 | 0.015 |
| all | ruin | 36 | 0.184 | 0.145 | 0.067 | 0.107 | 0.088 | 0.054 | 0.026 | 0.005 |
| mmvu | both right | 180 | 0.159 | 0.094 | 0.032 | 0.086 | 0.082 | 0.032 | 0.010 | 0.000 |
| mmvu | both wrong | 72 | 0.161 | 0.124 | 0.067 | 0.087 | 0.081 | 0.052 | 0.027 | 0.004 |
| mmvu | rescue | 27 | 0.136 | 0.123 | 0.084 | 0.105 | 0.092 | 0.053 | 0.030 | 0.017 |
| mmvu | ruin | 21 | 0.172 | 0.145 | 0.064 | 0.096 | 0.110 | 0.060 | 0.024 | 0.003 |
| mvbench | both right | 183 | 0.306 | 0.165 | 0.046 | 0.201 | 0.115 | 0.083 | 0.017 | 0.006 |
| mvbench | both wrong | 81 | 0.268 | 0.201 | 0.102 | 0.207 | 0.141 | 0.092 | 0.063 | 0.018 |
| mvbench | rescue | 15 | 0.224 | 0.129 | 0.105 | 0.047 | 0.122 | 0.110 | 0.043 | 0.011 |
| mvbench | ruin | 15 | 0.200 | 0.145 | 0.072 | 0.136 | 0.050 | 0.043 | 0.028 | 0.008 |
