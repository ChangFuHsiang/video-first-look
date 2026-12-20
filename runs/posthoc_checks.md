# Post-hoc checks on the test results (added after test was seen; not part of the frozen plan)

## 1. Does the evidence condition make skipping safer? (same number of skipped questions)

| model | split | n | skipped | conf+evidence: acc @ tokens | confidence only: acc @ tokens | only evidence version right / only confidence version right | p | confident but evidence<0: n, first-look acc, after thinking |
|---|---|---|---|---|---|---|---|---|
| 8B | dev | 200 | 115 | 70.5% @ 368 | 71.0% @ 337 | 0 / 1 | 1.000 | 13, 76.9%, 76.9% |
| 8B | test | 594 | 310 | 67.5% @ 363 | 68.2% @ 357 | 1 / 5 | 0.219 | 48, 75.0%, 72.9% |
| 2B | dev | 200 | 97 | 62.0% @ 666 | 62.5% @ 647 | 0 / 1 | 1.000 | 7, 71.4%, 71.4% |
| 2B | test | 594 | 313 | 63.0% @ 503 | 63.5% @ 494 | 1 / 4 | 0.375 | 15, 73.3%, 73.3% |

## 2. Same parameter grid with every evidence condition switched off, frozen on dev the same way

| model | variant | dev acc @ tokens | test acc @ tokens | params |
|---|---|---|---|---|
| 8B | ours (frozen) | 72.5% @ 128 | 67.3% @ 130 | {"lam0": 0.9, "lam": 0.85, "lam_r": 0.6, "k": 1, "gamma0": 0.0, "eta": 2.0, "scheme": "para"} |
| 8B | no evidence | 71.5% @ 119 | 67.2% @ 126 | {"lam0": 0.9, "lam": 0.85, "k": 1, "scheme": "fixed128"} |
| 8B | ours vs no evidence on test | | only ours right / only no-evidence right = 6 / 5, p = 1.000 | |
| 2B | ours (frozen) | 62.5% @ 317 | 62.0% @ 279 | {"lam0": 0.9, "lam": 0.85, "lam_r": 0.8, "k": 2, "gamma0": 0.0, "eta": 0.5, "scheme": "fixed128"} |
| 2B | no evidence | 63.5% @ 628 | 63.6% @ 466 | {"lam0": 1.01, "lam": 0.99, "k": 1, "scheme": "fixed128"} |
| 2B | ours vs no evidence on test | | only ours right / only no-evidence right = 10 / 20, p = 0.099 | |

## 3. What our frozen method does on test

| model | skipped (D1) | stopped early (D2) | ran to the end | reverted to first look (D3) | acc on skipped | reverts that were right |
|---|---|---|---|---|---|---|
| 8B | 310 | 202 | 82 | 0 | 83.9% | 0 / 0 |
| 2B | 313 | 193 | 88 | 11 | 73.8% | 3 / 11 |
