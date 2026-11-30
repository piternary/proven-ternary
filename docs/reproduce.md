# Reproducing every result

Run all commands from `ternary-step3/` unless a line says otherwise. Every script prints PASS or FAIL at the end,
and each one also runs its own planted-fault checks.

**Time and memory.** Run heavy jobs one at a time. Yosys on hw64 needs about 16 GB, preparing a 7B or 8B model about
35 GB, and the audits about 30 GB.

## 1. The prover

| Result | Command | Expect |
|---|---|---|
| Cells, adders and MACs proven; layered proof vs bit-level proof | `cd ternary-step2 && make all && make crosscheck` | SUCCESS; the two methods agree |
| Planted bugs fail | `cd ternary-step2 && make bug` | all 4 planted bugs caught |
| Judge suite: good designs accepted, every planted-bad design rejected | `make test` | ALL JUDGE TESTS PASS (~80 min) |

## 2. Hard-wired ternary blocks

| Result | Command | Expect |
|---|---|---|
| The official bests come from the generator | `python3 gen_hw.py weights/bitnet2b4t_l0_qproj_64x64.json cse_skew4 \| cmp - designs/hw64_cse_skew4.tdl` | no output (identical) |
| hw16 official score 9115 (4.0× the tree) | `python3 judge.py --problem hw16 designs/hw16_cse_skew4.tdl` | ACCEPTED; KV260 score (Vivado, 5 placements; ~1.5 h on a fresh machine, which also measures the two reference designs) |
| hw64 official score 149,543 (5.7× the tree) | `python3 judge.py --problem hw64 designs/hw64_cse_skew4.tdl` | ACCEPTED (~6 h) |
| Every official score in the paper's table, recomputed from Vivado's own reports of each placement | `python3 pnr/official_scores.py` (after the judge runs) | the 8 scores of `results/hardwired/kv260_official_scores.json` |
| On the chip: correct to 700 / 510 MHz | `python3 board/make_board.py hw16 designs/hw16_cse_skew4.tdl --build --board` (and `hw64 designs/hw64_cse_skew4.tdl`) | check ALL CORRECT, planted caught, SWEEP RESULT |
| Real BitNet activations through hw64 on the chip | `python3 demo/bitnet_demo.py prepare "Your text" --name mine`, then `sim mine`, then `run mine --design hw64_cse_skew4` | every token bit-exact |
| The AI design loop (paid API; set `DEEPSEEK_API_KEY`) | `python3 loop.py --api --problem hw16 --effort low --iters 6` | attempts in `runs/<date>/`, each judged |

## 3. Engines streaming weights from DDR

| Result | Command | Expect |
|---|---|---|
| Engine RTL simulation (13 cases, planted faults) | `python3 engine/eng_sim.py` | ALL PASS |
| 5-trit engine, 2 tokens per pass (16 cases; `--layer`: a real 2560×2560 layer) | `python3 engine/eng_sim5.py [--layer]` | ALL PASS |
| Converters: every input value checked exhaustively | `python3 engine/conv_check.py` | ALL PASS; `--plant` must FAIL |
| Output-layer engine (9 cases) | `python3 engine/head_sim.py [--real]` | ALL PASS |
| Four engines on the board: 121 µs per 2560×2560 layer | `python3 engine/build_eng.py --engines 4 --board` | all tokens exact, planted caught |
| bitnet.cpp's own 2-bit kernel on the board's CPU (the fair baseline) | `python3 engine/cpu_baseline/run_cpu_baseline.py [--layer]` | all rows exact; 535 µs per layer |

## 4. Whole models on the board

| Result | Command | Expect |
|---|---|---|
| BitNet 2B4T: model files (SHA-256 checked) and the reference runs (HF bf16, HF float32 exact, numpy) | `python3 engine/fetch_model.py && python3 engine/eng_model.py prepare` | the three runs write the same text |
| Certified output layer | `python3 engine/lm_head.py selftest && python3 engine/lm_head.py prepare && python3 engine/lm_head.py check` | 400/400 certified picks equal the full argmax; the negative control fails |
| BitNet 2B4T at 13.2 tokens/s, audited | `python3 engine/pack5.py && python3 engine/build_eng.py --engines 4 --head --eng5 && python3 engine/run_model.py --eng5` | audit PASS; 76.0 ms per generated token |
| bitnet.cpp, same model, same board: 3.1 tokens/s | `python3 engine/cpu_baseline/bitnet_e2e.py fetch`, `python3 engine/cpu_baseline/gguf_i2s_arm.py`, `python3 engine/cpu_baseline/bitnet_e2e.py build`, `... run` | same text |
| Falcon3-7B-1.58bit: PC preparation, PC dry run, stand-in audit | `python3 falcon/fetch.py`, `python3 falcon/model.py prepare\|head\|pack`, `python3 falcon/pc_check.py`, `python3 falcon/test_audit.py` | PASS; 5 corrupted copies must FAIL the audit |
| Falcon3-7B on the board: 4.6 tokens/s, audited | `python3 falcon/run_falcon.py --check`, then `python3 falcon/run_falcon.py` | audit PASS |
| BitCPM-CANN-8B: preparation and PC dry run | `python3 bitcpm/fetch.py 8b`, `python3 bitcpm/bc_prep.py prepare\|head\|pack`, `python3 bitcpm/bc_pc_check.py` | PASS (C code == numpy reference bit for bit) |
| BitCPM-CANN-8B on the board: 5.1 tokens/s, audited | `python3 bitcpm/run_bitcpm.py` (`--audit-only` re-audits the last run) | BITCPM-8B ON THE BOARD: PASS |
| Live demo: ask BitCPM-CANN-8B your own questions, the answer streams word by word (not audited: no per-run records) | `python3 bitcpm/bc_demo.py` (`--check`: the audited question must give the audited run's 20 tokens) | DEMO CHECK: PASS |

## 5. Answer quality (PC)

| Result | Command |
|---|---|
| ARC-Challenge, cloze (lm-eval-harness format) | `python3 quality/quality.py bitnet\|falcon\|bitcpm3b-int16\|bitcpm8b-int16` |
| ARC-Challenge, multiple choice | the same with `--mc` |

The models use the engines' exact arithmetic. Before scoring, each script checks that its model gives the same
first word as the stored reference run.

## 6. Ternary mixture of experts (GPU)

Run `ternary-step4-moe/kaggle_ternary_moe.ipynb` (seed 0) and `kaggle_ternary_moe_seed1.ipynb` on a Kaggle T4.
Running `python3 ternary-step4-moe/test_moe.py` gives 13 unit checks with planted faults.
