<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
  <img src="docs/logo.svg" alt="piternary logo: three cubes for the trit values +1, 0 and −1, with a π" width="96">
</picture>

# proven-ternary

**AI designs ternary AI hardware, and a formal proof checks every design.**

This repository takes ternary neural networks (every weight is −1, 0 or +1) from a formally proven circuit all the way
to whole language models writing text on a small FPGA board, the AMD Kria KV260. Two checks keep every result honest:

- **Proof before silicon.** Each arithmetic circuit is proven equal to a trusted reference by a layered Z3 prover
  before it is accepted. Design candidates come from an AI design loop (DeepSeek) and from code generators, and
  none of them is trusted.
- **Audit after silicon.** Each board run records every product the FPGA computed. A PC then recomputes all of them
  from the model's original published weights and replays the ARM's share bit for bit. Planted faults must be
  caught by every check.

## Results (KV260, measured)

| Model | Ternary weights | Tokens per second | Audit | ARC-Challenge (multiple choice) |
|---|---|---|---|---|
| Microsoft BitNet b1.58 2B4T | 2.08 B | **13.2** (bitnet.cpp on the same board: 3.1) | every product exact | 0.705 |
| TII Falcon3-7B-Instruct-1.58bit | 6.65 B | 4.6 | every product exact | 0.456 |
| OpenBMB BitCPM-CANN-8B | 7.58 B | 5.1 | every product exact | **0.832** |

Every output word is **certified**. The output layer runs on int8 engines and a rigorous error bound, and the word
is proven to be the same one the full float32 computation would pick.

- **Speed against the CPU:** 4.3× faster than bitnet.cpp generating the same text on the board's own four ARM
  cores, and 7.1× faster on the prompt.
- **Hard-wired circuits:** proven ternary matrix blocks of 16×16 and 64×64 weights run on the chip. On the
  official Vivado score they are 4.0× (16×16) and 5.7× (64×64) better than a plain adder tree. In clock sweeps on
  the real chip they stay correct up to 700 MHz (16×16) and 510 MHz (64×64), against worst-case predictions of
  455 and 353 MHz.
- **Answer quality:** the BitNet cloze score (acc_norm 0.492) reproduces the published 49.9, so the test setup
  matches the paper's.

Detailed results and logs are in [`results/`](results/); the method is described in the paper, [doi:10.5281/zenodo.24688832](https://doi.org/10.5281/zenodo.24688832).

## How it works

```
ternary-step1/   a 1-trit adder, proven two ways: the smallest end-to-end example
ternary-step2/   the TRUSTED prover: cells, contracts, layered Z3 proofs (prove.py), planted bugs
ternary-step3/   everything built on it:
  tdl.py, gen_hw.py      a trit-level design language and design generators (untrusted: every output is proven)
  judge.py, loop.py      proof + simulation + FPGA scoring; the AI design loop (DeepSeek / Gemini APIs)
  designs/, tests/       saved designs, planted-bad designs that must be rejected
  pnr/, board/           place and route (nextpnr, Vivado) and the KV260 board flow for hard-wired designs
  engine/                general ternary engines streaming weights from DDR (4 engines, 5 trits per byte),
                         the int8 output-layer engines with the certified argmax, BitNet 2B4T on the board
  falcon/, bitcpm/       the 7B and 8B models on the same bitstream (BitCPM: 16-bit activations as two byte slots)
  quality/               ARC-Challenge with the engines' exact arithmetic
ternary-step4-moe/       a small ternary mixture-of-experts study (Kaggle)
regression.sh            the daily regression: every proof, simulation and planted fault; the board if present
```

## Getting started

Start at level 1. Each level needs everything above it.

**1. Proofs and simulations (any Linux PC, minutes).**

```
sudo apt install iverilog verilator yosys python3-z3 make python3-numpy
cd ternary-step2 && make all && make bug        # prove the cells, adders and MACs; 4 planted bugs must fail
cd ../ternary-step3 && make test                 # the judge suite (needs Yosys with ~16 GB RAM for hw64; ~80 min)
cd .. && bash regression.sh --quick --no-board  # proofs, engine simulations, converters, certificate tests
```

**2. Models on the PC.** Create a Python environment and install the tested versions:

```
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

Then fetch and prepare the models (SHA-256 checked; several GB each; large outputs go under `BITCPM_DATA` /
`BITCPM_BOARD_DATA` for BitCPM):

```
cd ternary-step3
python3 engine/fetch_model.py && python3 engine/eng_model.py prepare && python3 engine/lm_head.py prepare
python3 falcon/fetch.py && python3 falcon/model.py prepare && python3 falcon/model.py head && python3 falcon/model.py pack
python3 bitcpm/fetch.py 8b && python3 bitcpm/bc_prep.py prepare && python3 bitcpm/bc_prep.py head && python3 bitcpm/bc_prep.py pack
python3 bitcpm/bc_pc_check.py          # the whole board program on the PC with emulated engines, audited
```

**3. FPGA builds:** AMD Vivado 2025.2 (free tier on Linux), part xck26-sfvc784-2LV-c.

```
python3 engine/build_eng.py --engines 4 --head --eng5     # bitstream + routed-netlist simulation checks
```

**4. The board:** a KV260 with Ubuntu 22.04, reachable as `ssh kria`, with a larger DMA area (cma=1600M). See
[`docs/board.md`](docs/board.md).

```
python3 engine/run_model.py --eng5    # BitNet 2B4T: generate, then audit on the PC
python3 bitcpm/run_bitcpm.py          # BitCPM-CANN-8B
```

Every script prints PASS or FAIL, and every PASS covers its planted-fault checks.
[`docs/reproduce.md`](docs/reproduce.md) lists the command behind every number above.

## Limits, stated plainly

- **Not everything is proven.** The proven parts are the ternary arithmetic cores and the hard-wired designs. The
  data-moving shells around them and the int8 output-layer engines are checked by simulation, by routed-netlist
  simulation, and by the per-run audit.
- **The certificate covers greedy decoding only:** it proves the top word, not sampling.
- **The board is memory-bound.** Most of each word's time is reading weights from DDR (about 13 GB/s); the logic
  is far from full.
- **One fair comparison only.** The CPU comparison is bitnet.cpp on the same board. A desktop CPU is much faster,
  and is not the point.
- **Model quality is the labs' own.** Falcon3's 1.58-bit conversion answers much worse than the natively trained
  BitNet and BitCPM models.

## How this was made

Claude (Anthropic) wrote most of the code and the text of the report under the author's direction; DeepSeek models
proposed circuit designs in the design loop. The author chose the experiments, ran them, checked the results and
edited the text. Nothing is accepted on trust:
every circuit is proven, every board run is audited, and every check has a planted fault that must fail.

## Licence

Apache-2.0 (see [`LICENSE`](LICENSE)). Third-party material and models are listed in [`NOTICE`](NOTICE). No model
weights are included except two small slices of BitNet b1.58 2B4T (MIT), and the scripts download and checksum
everything else.
