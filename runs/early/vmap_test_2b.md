# V-Map rules on our trajectories — Qwen/Qwen3-VL-2B-Thinking (test_2b)

items: 594; with early readouts: 594; failed early readouts: 0

## Replay check (stored probe vs re-read, same reasoning prefix)

| cut | n | same top answer | max abs prob diff (median / max) | invalid (argmax not a letter) |
|---|---|---|---|---|
| 0 | 594 | 592 | 0.0000 / 0.0829 | 0 of 594 |
| 8 | 594 | (no stored probe) | — | 0 of 594 |
| 16 | 594 | (no stored probe) | — | 0 of 594 |
| 32 | 592 | (no stored probe) | — | 0 of 592 |
| 64 | 574 | (no stored probe) | — | 0 of 574 |
| 128 | 477 | 473 | 0.0000 / 0.0684 | 0 of 477 |

## Accuracy and cost (reasoning tokens before the answer; probes = answer readouts)

| method | acc | reasoning tokens | probes | stopped early | stopped at 0 |
|---|---|---|---|---|---|
| full reasoning (ours B0) | 64.0% | 781 | 1.00 | 0% | 0% |
| Fixed0 | 57.2% | 0 | 1.00 | 100% | 100% |
| Fixed8 | 57.6% | 8 | 1.00 | 100% | 0% |
| Fixed16 | 57.7% | 16 | 1.00 | 100% | 0% |
| Fixed32 | 57.7% | 32 | 1.00 | 100% | 0% |
| Fixed64 | 57.4% | 63 | 1.00 | 97% | 0% |
| Fixed128 | 59.3% | 119 | 1.00 | 80% | 0% |
| Fixed256 | 60.1% | 210 | 1.00 | 63% | 0% |
| Fixed512 | 62.1% | 341 | 1.00 | 41% | 0% |
| V-MAP margin 0.75 (teammate's frozen point) | 60.4% | 209 | 3.07 | 92% | 61% |
| V-MAP margin 0.5 (post-hoc sensitivity) | 59.1% | 104 | 2.21 | 97% | 74% |
| V-MAP margin 0.9 (post-hoc sensitivity) | 62.3% | 320 | 3.84 | 85% | 49% |
| V-MAP .75, only 0/128/256/512 | 61.1% | 234 | 1.81 | 88% | 61% |
| V-MAP .75, without the 0 readout | 60.4% | 224 | 2.76 | 92% | 0% |
| ours frozen: B0_always_think | 64.0% | 781 | 1.00 |  |  |
| ours frozen: B1_no_think | 57.2% | 0 | 1.00 |  |  |
| ours frozen: B3_budget | 63.5% | 498 | 1.00 |  |  |
| ours frozen: B4_s2f | 59.9% | 99 | 1.00 |  |  |
| ours frozen: B5_deer | 63.5% | 505 | 3.94 |  |  |
| ours frozen: B6_relay1 | 63.8% | 525 | 3.19 |  |  |
| ours frozen: B7_va_gate | 64.0% | 640 | 1.67 |  |  |
| ours frozen: B8_hybrid | 63.6% | 461 | 4.54 |  |  |
| ours frozen: EGEE | 62.0% | 279 | 2.57 |  |  |
| ours frozen: EGEE_zero_tune | 61.4% | 206 | 4.59 |  |  |
| ours frozen: A3_no_evidence_check | 63.0% | 315 | 6.47 |  |  |
| ours frozen: A5_conf_revert | 61.1% | 321 | 6.60 |  |  |
| ours frozen: A6_blank_prior | 62.1% | 270 | 6.04 |  |  |

## Paired comparisons (row minus reference; 90% bootstrap CI; exact McNemar)

| method | vs | acc diff | 90% CI | McNemar p | only row right / only ref right |
|---|---|---|---|---|---|
| V-MAP margin 0.75 (teammate's frozen point) | full reasoning (ours B0) | -3.5pt | [-5.6, -1.7] | 0.004 | 14 / 35 |
| V-MAP margin 0.75 (teammate's frozen point) | Fixed0 | +3.2pt | [+1.2, +5.4] | 0.023 | 41 / 22 |
| V-MAP margin 0.75 (teammate's frozen point) | ours frozen: EGEE | -1.5pt | [-2.7, -0.5] | 0.035 | 3 / 12 |
| V-MAP margin 0.75 (teammate's frozen point) | ours frozen: B3_budget | -3.0pt | [-5.1, -1.2] | 0.015 | 16 / 34 |
| Fixed32 | full reasoning (ours B0) | -6.2pt | [-8.9, -3.4] | 0.000 | 35 / 72 |
| Fixed32 | Fixed0 | +0.5pt | [-1.0, +2.2] | 0.711 | 16 / 13 |
| Fixed32 | ours frozen: EGEE | -4.2pt | [-6.6, -2.0] | 0.005 | 25 / 50 |
| Fixed32 | ours frozen: B3_budget | -5.7pt | [-8.4, -3.0] | 0.001 | 32 / 66 |
| Fixed64 | full reasoning (ours B0) | -6.6pt | [-9.1, -4.0] | 0.000 | 26 / 65 |
| Fixed64 | Fixed0 | +0.2pt | [-1.7, +2.2] | 1.000 | 24 / 23 |
| Fixed64 | ours frozen: EGEE | -4.5pt | [-6.9, -2.2] | 0.002 | 24 / 51 |
| Fixed64 | ours frozen: B3_budget | -6.1pt | [-8.4, -3.5] | 0.000 | 23 / 59 |
| Fixed128 | full reasoning (ours B0) | -4.7pt | [-7.1, -2.4] | 0.001 | 22 / 50 |
| Fixed128 | Fixed0 | +2.0pt | [-0.2, +4.5] | 0.207 | 44 / 32 |
| Fixed128 | ours frozen: EGEE | -2.7pt | [-4.9, -0.5] | 0.064 | 25 / 41 |
| Fixed128 | ours frozen: B3_budget | -4.2pt | [-6.4, -2.0] | 0.002 | 19 / 44 |
| Fixed8 | full reasoning (ours B0) | -6.4pt | [-9.3, -3.7] | 0.000 | 37 / 75 |
| Fixed8 | Fixed0 | +0.3pt | [-0.7, +1.5] | 0.804 | 9 / 7 |
| Fixed8 | ours frozen: EGEE | -4.4pt | [-6.7, -2.0] | 0.004 | 25 / 51 |
| Fixed8 | ours frozen: B3_budget | -5.9pt | [-8.6, -3.2] | 0.001 | 34 / 69 |
| Fixed16 | full reasoning (ours B0) | -6.2pt | [-9.1, -3.5] | 0.001 | 39 / 76 |
| Fixed16 | Fixed0 | +0.5pt | [-0.5, +1.7] | 0.607 | 9 / 6 |
| Fixed16 | ours frozen: EGEE | -4.2pt | [-6.6, -2.0] | 0.007 | 27 / 52 |
| Fixed16 | ours frozen: B3_budget | -5.7pt | [-8.6, -3.0] | 0.001 | 36 / 70 |

### mmvu (n=300)

| method | acc | reasoning tokens |
|---|---|---|
| full reasoning (ours B0) | 65.0% | 1037 |
| Fixed0 | 54.0% | 0 |
| Fixed8 | 54.3% | 8 |
| Fixed16 | 54.0% | 16 |
| Fixed32 | 54.0% | 32 |
| Fixed64 | 54.3% | 64 |
| Fixed128 | 57.3% | 125 |
| Fixed256 | 58.7% | 233 |
| Fixed512 | 61.7% | 403 |
| V-MAP margin 0.75 (teammate's frozen point) | 60.3% | 294 |
| V-MAP margin 0.5 (post-hoc sensitivity) | 57.3% | 159 |
| V-MAP margin 0.9 (post-hoc sensitivity) | 62.7% | 428 |
| V-MAP .75, only 0/128/256/512 | 60.7% | 306 |
| V-MAP .75, without the 0 readout | 60.3% | 319 |
| ours frozen: B0_always_think | 65.0% | 1037 |
| ours frozen: B1_no_think | 54.0% | 0 |
| ours frozen: B3_budget | 64.0% | 618 |
| ours frozen: B4_s2f | 56.0% | 130 |
| ours frozen: B5_deer | 64.7% | 647 |
| ours frozen: B6_relay1 | 64.7% | 643 |
| ours frozen: B7_va_gate | 64.3% | 867 |
| ours frozen: B8_hybrid | 64.7% | 589 |
| ours frozen: EGEE | 61.0% | 362 |
| ours frozen: EGEE_zero_tune | 61.3% | 294 |
| ours frozen: A3_no_evidence_check | 63.3% | 408 |
| ours frozen: A5_conf_revert | 60.0% | 418 |
| ours frozen: A6_blank_prior | 61.3% | 358 |

### mvbench (n=294)

| method | acc | reasoning tokens |
|---|---|---|
| full reasoning (ours B0) | 62.9% | 519 |
| Fixed0 | 60.5% | 0 |
| Fixed8 | 60.9% | 8 |
| Fixed16 | 61.6% | 16 |
| Fixed32 | 61.6% | 32 |
| Fixed64 | 60.5% | 63 |
| Fixed128 | 61.2% | 113 |
| Fixed256 | 61.6% | 185 |
| Fixed512 | 62.6% | 278 |
| V-MAP margin 0.75 (teammate's frozen point) | 60.5% | 122 |
| V-MAP margin 0.5 (post-hoc sensitivity) | 60.9% | 48 |
| V-MAP margin 0.9 (post-hoc sensitivity) | 61.9% | 209 |
| V-MAP .75, only 0/128/256/512 | 61.6% | 160 |
| V-MAP .75, without the 0 readout | 60.5% | 128 |
| ours frozen: B0_always_think | 62.9% | 519 |
| ours frozen: B1_no_think | 60.5% | 0 |
| ours frozen: B3_budget | 62.9% | 376 |
| ours frozen: B4_s2f | 63.9% | 67 |
| ours frozen: B5_deer | 62.2% | 360 |
| ours frozen: B6_relay1 | 62.9% | 405 |
| ours frozen: B7_va_gate | 63.6% | 408 |
| ours frozen: B8_hybrid | 62.6% | 329 |
| ours frozen: EGEE | 62.9% | 194 |
| ours frozen: EGEE_zero_tune | 61.6% | 115 |
| ours frozen: A3_no_evidence_check | 62.6% | 221 |
| ours frozen: A5_conf_revert | 62.2% | 222 |
| ours frozen: A6_blank_prior | 62.9% | 180 |

## Rescue / ruin against full reasoning (teammate's headroom analysis on our data)

Low margin = 1 − (top-two margin) at the reference readout. 'Video dependence' = JSD between the readouts with and without the video after the same reasoning prefix (at 0: video vs text-only prior). AUROC > .5 means the score is higher for rescue than for ruin.

#### No reasoning: reference = readout at 0 reasoning tokens (items whose reasoning reaches it)

| subset | n | both right | both wrong | rescue (ref wrong, full right) | ruin (ref right, full wrong) | AUROC low margin → ref wrong | → rescue vs all | → rescue vs ruin [90% CI] | video dependence → rescue vs ruin |
|---|---|---|---|---|---|---|---|---|---|
| all | 594 | 305 | 179 | 75 | 35 | 0.758 | 0.760 | 0.562 [0.47, 0.65] | 0.441 |
| mmvu | 300 | 147 | 90 | 48 | 15 | 0.743 | 0.719 | 0.542 [0.40, 0.68] | 0.589 |
| mvbench | 294 | 158 | 89 | 27 | 20 | 0.773 | 0.817 | 0.596 [0.46, 0.74] | 0.319 |

#### Fixed32: reference = readout at 32 reasoning tokens (items whose reasoning reaches it)

| subset | n | both right | both wrong | rescue (ref wrong, full right) | ruin (ref right, full wrong) | AUROC low margin → ref wrong | → rescue vs all | → rescue vs ruin [90% CI] | video dependence → rescue vs ruin |
|---|---|---|---|---|---|---|---|---|---|
| all | 592 | 306 | 179 | 72 | 35 | 0.744 | 0.766 | 0.469 [0.37, 0.57] | 0.453 |
| mmvu | 300 | 147 | 90 | 48 | 15 | 0.746 | 0.714 | 0.471 [0.32, 0.63] | 0.537 |
| mvbench | 292 | 159 | 89 | 24 | 20 | 0.736 | 0.818 | 0.487 [0.35, 0.64] | 0.396 |

## Video dependence along the reasoning, by what reasoning did to the answer

Strata compare the answer without reasoning (readout at 0) with the answer after full reasoning. Dependence = JSD between the readouts with and without the video after the same reasoning prefix (full re-prefill without the video, not a cache mask). Mean over items; — = no readout there.

| subset | stratum | n | at 0 (vs text-only) | at 32 tokens | at 128 tokens | 0–10% of reasoning | 10–25% of reasoning | 25–50% of reasoning | 50–75% of reasoning | 75–100% of reasoning |
|---|---|---|---|---|---|---|---|---|---|---|
| all | both right | 305 | 0.228 | 0.152 | 0.065 | 0.140 | 0.106 | 0.065 | 0.029 | 0.005 |
| all | both wrong | 179 | 0.188 | 0.142 | 0.072 | 0.103 | 0.091 | 0.056 | 0.030 | 0.012 |
| all | rescue | 75 | 0.146 | 0.131 | 0.071 | 0.098 | 0.085 | 0.052 | 0.027 | 0.010 |
| all | ruin | 35 | 0.208 | 0.159 | 0.082 | 0.099 | 0.095 | 0.062 | 0.036 | 0.018 |
| mmvu | both right | 147 | 0.178 | 0.125 | 0.060 | 0.124 | 0.082 | 0.045 | 0.010 | 0.002 |
| mmvu | both wrong | 90 | 0.154 | 0.130 | 0.080 | 0.095 | 0.087 | 0.048 | 0.026 | 0.013 |
| mmvu | rescue | 48 | 0.149 | 0.130 | 0.084 | 0.113 | 0.093 | 0.055 | 0.021 | 0.009 |
| mmvu | ruin | 15 | 0.132 | 0.113 | 0.050 | 0.078 | 0.060 | 0.038 | 0.012 | 0.002 |
| mvbench | both right | 158 | 0.275 | 0.177 | 0.072 | 0.164 | 0.139 | 0.088 | 0.052 | 0.008 |
| mvbench | both wrong | 89 | 0.222 | 0.155 | 0.062 | 0.119 | 0.098 | 0.066 | 0.033 | 0.012 |
| mvbench | rescue | 27 | 0.142 | 0.133 | 0.043 | 0.061 | 0.069 | 0.046 | 0.040 | 0.013 |
| mvbench | ruin | 20 | 0.266 | 0.193 | 0.108 | 0.124 | 0.124 | 0.079 | 0.055 | 0.031 |
