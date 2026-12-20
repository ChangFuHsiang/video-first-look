# More frames vs more thinking (8B, tuning questions, exploratory)

questions: 200; visual tokens median 32 frames 2936, 64 frames 5872

## Accuracy and model time

| setting | all | mmvu | mvbench | mean model time (s) | median (s) |
|---|---|---|---|---|---|
| 32 frames, no thinking | 70.5% | 70.0% | 71.0% | 1.00 | 1.09 |
| 64 frames, no thinking | 68.5% | 69.0% | 68.0% | 1.95 | 2.18 |
| 32 frames, think to the end | 71.5% | 68.0% | 75.0% | 25.06 | 10.82 |

CPU preprocessing per readout (mean): 32 frames 0.05s, 64 frames 0.09s; video decoding (shared) 3.40s

## Paired comparisons

| row vs reference | diff | only row right / only reference right | p |
|---|---|---|---|
| 64 frames no thinking vs 32 frames thinking | -3.0pt | 12 / 18 | 0.362 |
| 64 frames no thinking vs 32 frames no thinking | -2.0pt | 2 / 6 | 0.289 |
| 32 frames thinking vs 32 frames no thinking | +1.0pt | 16 / 14 | 0.856 |

64 frames changed the answer on 12 questions: wrong->right 2, right->wrong 6, wrong->wrong 4

## Only when unsure: first look with 32 frames; below the threshold, look again or think

| threshold | unsure questions | look again with 64 frames: acc / mean time | think to the end: acc / mean time / tokens | only look-again right / only think right | p |
|---|---|---|---|---|---|
| 0.80 | 53 | 69.5% / 1.48s | 71.0% / 11.66s / 258 | 8 / 11 | 0.648 |
| 0.90 | 74 | 69.5% / 1.71s | 70.5% / 14.19s / 319 | 10 / 12 | 0.832 |
| 0.95 | 91 | 68.5% / 1.87s | 71.5% / 15.88s / 358 | 11 / 17 | 0.345 |
| always (no first-look gate) | 200 | 68.5% / 2.95s | 71.5% / 26.07s / 596 | 12 / 18 | 0.362 |

confidence-correctness AUROC: 32 frames 0.811, 64 frames 0.818
