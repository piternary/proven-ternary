#!/bin/bash
# Daily regression for the ternary project (run ALONE: the judge suite synthesises and runs Vivado).
#
#   bash regression.sh              everything; the board part runs only if `ssh kria` answers
#   bash regression.sh --no-board   skip the board even if it is on
#   bash regression.sh --quick      skip the 80-minute judge suite (Step 2, cross-checks, board only)
#
# Log: regression-logs/<date>.log; a summary table at the end; exit 1 if anything failed.
set -u
ARGS=" $* "     # saved once: later steps reuse "set --" for their own loops (21 Nov 2026: that silently dropped --no-board)
cd "$(dirname "$(readlink -f "$0")")"
ROOT=$PWD
mkdir -p regression-logs
LOG="$ROOT/regression-logs/$(date +%F_%H%M).log"
DEMO_PY="$HOME/.local/lib/ternary-demo"
declare -a NAMES RESULTS
fails=0
skips=0
# torch for the model checks: this PC keeps it in a pip --target folder; a fresh clone uses its own environment (venv)
PYENV=()
[ -d "$DEMO_PY" ] && PYENV=(env PYTHONPATH="$DEMO_PY")
has_torch() { "${PYENV[@]}" python3 -c "import torch" 2>/dev/null; }

record() {   # record NAME OK(0/1) DETAIL
    NAMES+=("$1"); if [ "$2" = 0 ]; then RESULTS+=("PASS  $3"); else RESULTS+=("FAIL  $3"); fails=$((fails + 1)); fi
    echo "=== $1: ${RESULTS[-1]}" | tee -a "$LOG"
}

skip() {     # skip NAME WHY: data not prepared in this checkout; listed in the summary, not counted as a failure
    NAMES+=("$1"); RESULTS+=("SKIP  $2"); skips=$((skips + 1))
    echo "=== $1: ${RESULTS[-1]}" | tee -a "$LOG"
}

run() {      # run NAME DIR CMD... ; output to the log, returns the command's exit code, output in $OUT
    local name=$1 dir=$2; shift 2
    echo "=== $name ($(date +%T)): $*" >> "$LOG"
    local t0=$SECONDS
    OUT=$(cd "$dir" && "$@" 2>&1); local rc=$?
    echo "$OUT" >> "$LOG"
    echo "--- exit $rc, $((SECONDS - t0)) s" >> "$LOG"
    TOOK=$((SECONDS - t0))
    return $rc
}

echo "Regression started $(date)" | tee "$LOG"

# 1. judge test suite (proofs, planted designs, synthesis, KV260 netlist check): ~80 min
if [[ "$ARGS" != *" --quick "* ]]; then
    run "judge suite" ternary-step3 make test; rc=$?
    ok=$([ $rc = 0 ] && grep -q "ALL JUDGE TESTS PASS" <<< "$OUT" && echo 0 || echo 1)
    record "judge suite" "$ok" "make test ($((TOOK / 60)) min)"
fi

# 2. Step 2 prover: all levels pass; every planted bug fails; bit-level and structural proofs agree
run "step2 all" ternary-step2 make all; rc=$?
record "step2 all" "$([ $rc = 0 ] && echo 0 || echo 1)" "make all (${TOOK} s)"
run "step2 bug" ternary-step2 make bug
n=$(grep -cE "PROOF: FAILED" <<< "$OUT")
record "step2 planted bugs" "$([ "$n" -ge 4 ] && echo 0 || echo 1)" "$n of 4 planted bugs caught"
run "step2 crosscheck" ternary-step2 make crosscheck
s=$(grep -cE "SUCCESS" <<< "$OUT"); f=$(grep -cE "FAILED" <<< "$OUT")
record "step2 crosscheck" "$([ "$s" = 4 ] && [ "$f" = 4 ] && echo 0 || echo 1)" "$s good designs pass, $f planted fail (want 4 + 4)"

# 2b. digit-skewed designs (the official bests): the generator still reproduces both byte for
#     byte, and the chunk-claim checks pass (wrong skewed design rejected even with lying
#     claims, damaged claims ignored). ~1 min; the full suite above also runs these checks.
same=0
for p in "hw16 16x16" "hw64 64x64"; do
    set -- $p
    run "regen $1" ternary-step3 bash -c "python3 gen_hw.py weights/bitnet2b4t_l0_qproj_$2.json cse_skew4 | cmp - designs/$1_cse_skew4.tdl" && same=$((same + 1))
done
record "skew generator" "$([ $same = 2 ] && echo 0 || echo 1)" "$same of 2 official bests regenerate identically"
run "skew claims" ternary-step3 python3 tests/tamper_hw_hints.py --claims-only; rc=$?
n=$(grep -c "^  ok" <<< "$OUT")
record "skew claim checks" "$([ $rc = 0 ] && [ "$n" = 8 ] && echo 0 || echo 1)" "$n of 8 checks ok (${TOOK} s)"

# 3. real-data demo: numpy emulation vs Hugging Face's PyTorch code (cached tokens, ~2 s)
if ! has_torch; then
    skip "demo vs PyTorch" "needs torch (pip install -r requirements.txt)"
elif [ ! -f ternary-step3/demo/out/ternary_sentence.json ]; then
    skip "demo vs PyTorch" "needs demo data: python3 demo/bitnet_demo.py prepare \"Ternary hardware can run AI with almost no multiplications.\" --name ternary_sentence"
else
    run "demo crosscheck" ternary-step3 "${PYENV[@]}" python3 demo/crosscheck_torch.py 300; rc=$?
    record "demo vs PyTorch" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "8-bit activations" <<< "$OUT" | cut -c1-80)"
fi

# 3b. ternary mixture-of-experts model code (step 4 folder): unit tests with planted faults, ~5 s
if has_torch; then
    run "moe tests" ternary-step4-moe "${PYENV[@]}" python3 test_moe.py; rc=$?
    record "moe model tests" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -c "^  ok" <<< "$OUT") checks ok"
else
    skip "moe model tests" "needs torch (pip install -r requirements.txt)"
fi

# 3c. general ternary engine (milestone 1): core proof + shell simulation vs numpy, 2 planted faults, ~30 s
run "engine sim" ternary-step3 python3 engine/eng_sim.py; rc=$?
record "engine simulation" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -c "^  ok" <<< "$OUT") of $(grep -c "^  ok\|^  FAIL" <<< "$OUT") checks ok"
# 3c'. the engine's number converters on every possible input (256 + 4,782,969 values), ~3 min
run "engine converters" ternary-step3 python3 engine/conv_check.py; rc=$?
record "engine converters" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -c "^  ok" <<< "$OUT") of 4 checks ok"
# 3d. the board script (rows split over 4 engines, speed balancing, planted faults) against a software model, ~3 min
if [ -f ternary-step3/engine/data/l0_qproj.npz ]; then
    run "engine board model" ternary-step3 python3 engine/eng_board_model.py; rc=$?
    record "engine board script (model)" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -c "^  ok" <<< "$OUT") of 3 checks ok"
else
    skip "engine board script (model)" "needs engine/data/l0_qproj.npz: python3 engine/eng_layer.py prepare"
fi
# 3e. the layer-0 board script (all 7 matrices, fused and single runs, planted faults) against the same model, ~1 min
if [ -f ternary-step3/engine/data/l0_all.npz ]; then
    run "layer0 board model" ternary-step3 python3 engine/eng_board_model.py --l0; rc=$?
    record "layer 0 script (model)" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -c "^  ok" <<< "$OUT") of 3 checks ok"
else
    skip "layer 0 script (model)" "needs engine/data/l0_all.npz: python3 engine/eng_l0.py prepare"
fi
# 3f. the output-layer engine (milestone 6): int8 x int16 RTL vs exact numpy, 4 planted faults, ~5 s; the certified
# argmax on random cases + negative control (bound shrunk 20x must go wrong), ~1 s; the certificate on the 29 real
# hidden states of the last whole-model board run (engine/out4/board_out.npz; data: engine/lm_head.py prepare), ~1 min
run "head engine sim" ternary-step3 python3 engine/head_sim.py; rc=$?
record "head engine simulation" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -c "^  ok" <<< "$OUT") of $(grep -c "^  ok\|^  FAIL" <<< "$OUT") checks ok"
run "lm head certificate" ternary-step3 python3 engine/lm_head.py selftest; rc=$?
record "certificate selftest" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "NEGATIVE" <<< "$OUT" | sed 's/^ *//' | cut -c1-80)"
if [ -f ternary-step3/engine/data/model/head.npz ] && [ -f ternary-step3/engine/out4/board_out.npz ]; then
    run "lm head real" ternary-step3 python3 engine/lm_head.py check; rc=$?
    record "certificate on real data" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "candidates per position" <<< "$OUT" | sed 's/^ *//' | cut -c1-80)"
else
    skip "certificate on real data" "needs engine/lm_head.py prepare and a whole-model board run (engine/run_model.py)"
fi
# 3g. milestone 8 engine (tern_eng5: 5 trits per byte, 2 tokens per pass): core 5 x 16 proven at (2,6) and (6,14),
# the weight decoder on all 256 bytes (+ a planted wrong entry), 14 RTL cases incl. planted faults, ~2 min
run "engine5 sim" ternary-step3 python3 engine/eng_sim5.py; rc=$?
record "engine 5-trit simulation" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -c "^  ok" <<< "$OUT") of $(grep -c "^  ok\|^  FAIL" <<< "$OUT") checks ok"
# 3h. Falcon 7B board code on the PC with stand-in hardware (20 Nov 2026): per-layer DMA buffers hold every run's
# bytes; the output layer split between head engines and ARM gives exact sums / same tokens on 24 real positions;
# planted head weight; 2 negative controls (layout mistakes) must be caught. ~1 min; needs falcon/data (model.py)
if [ -f ternary-step3/falcon/data/head_w.bin ]; then
    run "falcon head split" ternary-step3 python3 falcon/test_head_split.py; rc=$?
    record "falcon board code (stand-in)" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "real positions" <<< "$OUT" | sed 's/^ *//' | cut -c1-90)"
else
    skip "falcon board code (stand-in)" "needs falcon/data: python3 falcon/fetch.py, then falcon/model.py prepare, head, pack"
fi

# 4. the real chip, if the board is on
if [[ "$ARGS" != *" --no-board "* ]] && ssh -o BatchMode=yes -o ConnectTimeout=8 kria true 2>/dev/null; then
    # the official bests (packages built 18 Nov 2026; rebuild with make_board.py ... --build)
    for d in "hw16 designs/hw16_cse_skew4.tdl" "hw64 designs/hw64_cse_skew4.tdl"; do
        set -- $d
        run "board $1" ternary-step3 python3 board/make_board.py $1 $2 --board; rc=$?
        record "board $1" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "real chip:" <<< "$OUT" | sed 's/^ *//' | cut -c1-90)"
    done
    run "board demo" ternary-step3 python3 demo/bitnet_demo.py run ternary_sentence --design hw64_cse_skew4; rc=$?
    record "board real data" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "RESULT" <<< "$OUT" | cut -c9-70)"
    # whole 2560 x 2560 layer streamed from DDR, measured clock, planted weight change (package built 18 Nov 2026)
    # (19 Nov 2026: the milestone 1 single-engine step was retired. Its package's eng_board.py predates the milestone 3
    # cache fix (no DC CIVAC flushes), so the engine can read stale weights; it failed for that reason on 19 Nov 18:00.
    # One engine is still measured by the milestone 3 step below, with flushes.)
    # four engines on HP0-HP3, x and y by DMA, start all (milestone 3; package engine/out4; rebuild with
    # build_eng.py --engines 4). The milestone 2 package is archived in engine/out4_m2.
    run "board engine x4" ternary-step3 python3 engine/build_eng.py --engines 4 --board-only; rc=$?
    record "board engine x4" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "  engine:" <<< "$OUT" | sed 's/^ *//' | cut -c1-80)"
    # every ternary matrix of layer 0 (q k v o gate up down; real activations from HF's layer-0 code; data from
    # engine/eng_l0.py prepare) on the four engines, every row exact, planted faults (19 Nov 2026)
    run "board layer 0" ternary-step3 python3 engine/run_l0.py; rc=$?
    record "board layer 0 (7 mats)" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "  per token" <<< "$OUT" | sed 's/^ *//' | cut -c1-90)"
    # the whole model (30 layers, every ternary product on the engines, the rest on the ARM) generating 16 tokens;
    # every product and every int8 activation audited on the PC (data: engine/fetch_model.py + engine/eng_model.py
    # prepare; 19 Nov 2026)
    run "board whole model" ternary-step3 python3 engine/run_model.py; rc=$?
    record "board whole model" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "  per prompt token" <<< "$OUT" | sed 's/^ *//' | cut -c1-90)"
    # milestone 6: the same, with the output layer on the 4 head engines + the certified argmax (package engine/out4h,
    # build_eng.py --engines 4 --head; data engine/lm_head.py prepare); every head sum, candidate set and token audited
    run "board whole model head" ternary-step3 python3 engine/run_model.py --head; rc=$?
    record "board whole model + head" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "per generated token" <<< "$OUT" | sed 's/^.*per generated token/per generated token/' | cut -c1-90)"
    # milestone 8: tern_eng5 engines (5 trits per byte, 417 MB of weights; prompt tokens two per pass) + head engines
    # (package engine/out5: build_eng.py --engines 4 --head --eng5; weights engine/pack5.py); everything audited as above
    run "board whole model eng5" ternary-step3 python3 engine/run_model.py --eng5; rc=$?
    record "board whole model, 5-trit" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "  per prompt token" <<< "$OUT" | sed 's/^ *//' | cut -c1-100)"
    # BitCPM-CANN-8B (21 Nov 2026): same ternary-eng5 bitstream, int16 activations as hi/lo bytes in the two token slots,
    # output layer split between head engines and the ARM; 20 tokens; the PC audit recomputes all 139.9 M engine
    # results from the original checkpoint, replays the ARM side bit for bit, checks planted weights. ~20 min.
    # Needs the USB stick mounted on the board (sudo mount -o noatime LABEL=ternary /mnt/ternary) and /data/bitcpm/8b-board.
    if [ -f /data/bitcpm/8b-board/meta.json ] && ssh -o BatchMode=yes kria 'test -f /mnt/ternary/bitcpm-data/eng_w5.bin'; then
        run "board bitcpm 8b" ternary-step3 python3 bitcpm/run_bitcpm.py; rc=$?
        ok=$([ $rc = 0 ] && grep -q "BITCPM-8B ON THE BOARD: PASS" <<< "$OUT" && echo 0 || echo 1)
        record "board BitCPM-8B" "$ok" "$(grep -m1 "per generated token" <<< "$OUT" | sed 's/^.*-> //' | cut -c1-40), audit $(grep -m1 "BITCPM AUDIT" <<< "$OUT" | sed 's/^.*: //' | cut -c1-30)"
        # the live demo program (bitcpm/bc_demo.py, 22 Nov 2026): the audited run's question through the demo must give
        # the audited run's 20 tokens (same model, longer rotary tables, no records), ~5 min
        run "board bitcpm demo" ternary-step3 python3 bitcpm/bc_demo.py --check; rc=$?
        ok=$([ $rc = 0 ] && grep -q "DEMO CHECK: PASS" <<< "$OUT" && echo 0 || echo 1)
        record "board BitCPM-8B demo" "$ok" "$(grep -m1 "tokens at" <<< "$OUT" | sed 's/^ *//' | cut -c1-70)"
    else
        record "board BitCPM-8B" 1 "skipped: stick not mounted on the board or /data/bitcpm/8b-board missing"
    fi
    # bitnet.cpp itself generating the same text on the 4 ARM cores (build once: bitnet_e2e.py fetch/build; model
    # repacked for ARM by gguf_i2s_arm.py), 19 Nov 2026
    run "bitnet.cpp whole model" ternary-step3 python3 engine/cpu_baseline/bitnet_e2e.py run; rc=$?
    record "bitnet.cpp whole model" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "generation:" <<< "$OUT" | sed 's/^ *//' | cut -c1-80)"
    run "cpu baseline layer" ternary-step3 python3 engine/cpu_baseline/run_cpu_baseline.py --layer; rc=$?
    record "bitnet.cpp layer 0" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "  layer 0, all 7" <<< "$OUT" | sed 's/^ *//' | cut -c1-80)"
    # the fair CPU baseline: bitnet.cpp's own 2-bit kernel on the board's 4 ARM cores, exact + planted
    run "cpu baseline" ternary-step3 python3 engine/cpu_baseline/run_cpu_baseline.py; rc=$?
    record "bitnet.cpp on the ARM" "$([ $rc = 0 ] && echo 0 || echo 1)" "$(grep -m1 "block_call, 4" <<< "$OUT" | sed 's/^ *//' | cut -c1-80)"
else
    echo "=== board: skipped (not reachable as kria, or --no-board)" | tee -a "$LOG"
fi

echo | tee -a "$LOG"
echo "SUMMARY $(date)" | tee -a "$LOG"
for i in "${!NAMES[@]}"; do printf "  %-20s %s\n" "${NAMES[$i]}" "${RESULTS[$i]}" | tee -a "$LOG"; done
if [ $fails = 0 ]; then echo "REGRESSION: ALL PASS$([ $skips -gt 0 ] && echo " ($skips skipped: data not prepared in this checkout)")" | tee -a "$LOG"; else echo "REGRESSION: $fails FAILED (see $LOG)" | tee -a "$LOG"; fi
exit $([ $fails = 0 ] && echo 0 || echo 1)
