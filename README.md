# 影片推理模型多半看第一眼就決定答案

MAI 期末專題中 Qwen3-VL 這一條線的程式碼和實驗讀數。

我們比較「看完影片直接答」（第一眼）和「推理完再答」，並測試能不能提早停止推理。

## 先跑這個（不需要 GPU，約 10 秒）

```bash
pip install -r requirements.txt
./reproduce.sh
```

會從 `runs/` 裡存好的讀數重新算出所有表格。需要 Python 3.10 以上。

## 誰做了什麼

- **這個 repo：** Qwen3-VL-8B／2B-Thinking 的推理、讀答案、停止方法和分析。
- **隊友：** V-MAP 停止規則和 Video-R1-7B 的實驗，在 [Tekai-Yen/V-Map](https://github.com/Tekai-Yen/V-Map)。
- **交叉測試：** `compare_vmap.py` 把隊友的規則照公開說明重寫，套到我們的推理紀錄上。規則是隊友的，實驗是這邊跑的。

## 主要結果（594 題測試題）

| | 8B 第 1 次 | 8B 第 2 次 | 2B 第 1 次 | 2B 第 2 次 |
|---|---|---|---|---|
| 不推理（第一眼） | 67.2% | 66.3% | 57.2% | 57.1% |
| 推理完 | 68.2% | 71.0% | 64.0% | 62.3% |
| 固定推理上限（8B 256／2B 1024 token） | 68.0% | 69.0% | 63.5% | 60.6% |
| 我們的方法 | 67.3% | 69.5% | 62.0% | 60.3% |

兩次只差隨機種子，參數不變。第 3 次還在跑。影片證據沒有帶來額外幫助，細節在 `runs/posthoc_checks.md`。

不給影片時，推理幾乎不加分（第 1 次）：8B 是 0.0 分，2B 是 +0.8 分，都不顯著；有影片時分別是 +1.0 和 +6.7 分。細節在 `runs/analysis/gpu_extra.md`。

## 重要程式碼

| 想看什麼 | 檔案 |
|---|---|
| 在推理中途讀出答案 | `code/egee/probe.py`、`code/egee/runner.py` |
| 在哪些位置讀答案 | `code/egee/checkpoints.py` |
| 影片證據怎麼算 | `code/egee/signals.py` |
| **我們的方法和所有對照方法** | `code/egee/policies.py` |
| 每個方法試了哪些參數 | `code/egee/evaluate.py` 開頭的 `SWEEPS` |
| 抽題、調參題和測試題怎麼分 | `code/egee/data.py` |
| 推理的主流程 | `code/scripts/run_pilot.py` |

分析程式（都在 `code/scripts/`）：

| 檔案 | 內容 | 結果 |
|---|---|---|
| `freeze_ops.py` | 用 200 題調參題選參數 | `code/configs/frozen_*.json` |
| `eval_frozen.py` | 選好的參數在測試題上的結果 | `runs/test_*/frozen_eval.md` |
| `analyze_inputs.py` | 有無影片、有無推理的比較 | `runs/analysis/inputs.md` |
| `analyze_report.py` | 主表、答案何時定下來、改對和改錯 | `runs/analysis/report_extra_*.md` |
| `compare_seeds.py` | 不同隨機種子的比較 | `runs/analysis/seeds.md` |
| `posthoc_checks.py` | 拿掉影片證據的比較 | `runs/posthoc_checks.md` |
| `run_frame_controls.py`、`run_blind_reasoning.py`、`analyze_gpu_extra.py` | 打亂畫面、減少畫面、不給影片的推理 | `runs/analysis/gpu_extra.md` |
| `run_early_readouts.py`、`compare_vmap.py` | 隊友的規則套到我們的模型 | `runs/early/vmap_test_*.md` |
| `run_frames.py`、`analyze_frames.py` | 64 張和 32 張畫面的比較 | `runs/frames_8b/report.md` |

程式和結果裡的代號：

| 代號 | 意思 |
|---|---|
| `EGEE` | 我們的方法 |
| `EGEE_zero_tune` | 我們的方法，只試 5 組參數 |
| `B0_always_think`／`B1_no_think` | 推理完／不推理 |
| `B3_budget` | 固定推理上限 |
| `B4_s2f`／`B5_deer`／`B6_relay1` | S2F／DEER／RELAY 第一階段 |
| `B7_va_gate`／`B8_hybrid` | VideoAuto-R1 的開頭判斷／再加上 DEER |
| `pilot_2b` | 2B 的 200 題調參題 |

## 重新跑模型（需要 GPU）

8B 用 4-bit 量化，在 12 GB 的 GPU 上跑過。需要 Linux、CUDA 和 `requirements-gpu.txt`。模型和影片會從 Hugging Face 下載，請先確認硬碟空間。

```bash
pip install -r requirements.txt -r requirements-gpu.txt
cd code
for stage in download prep generate probe analyze; do
  python scripts/run_pilot.py --config configs/test_8b.json --stage $stage
done
```

- 新結果寫到 `runs_new/`，不會蓋掉 `runs/`。中斷後重跑會接著做。
- 調參題用 `pilot.json`（2B）和 `dev_8b.json`（8B）。
- 換種子時，不要對 `_seed1`、`_seed2` 的設定跑 `prep`，因為種子也會影響抽題。請改成把原本那次的 `items.jsonl` 複製到新的資料夾。
- 8B 測試題的推理加讀答案要好幾個小時。

## 資料說明

- `runs/` 只放題目編號、正確選項字母和模型的讀數。**不含**題目文字、選項內容、影片和推理全文，這些請從 [MMVU](https://huggingface.co/datasets/yale-nlp/MMVU) 和 [MVBench](https://huggingface.co/datasets/OpenGVLab/MVBench) 取得，並遵守它們的條款。
- MVBench 只用 20 個任務中的 14 個，原因寫在 `code/egee/data.py`。
- 看到測試結果後才加的分析，檔案開頭都有註明 post-hoc。
