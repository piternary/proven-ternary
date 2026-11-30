#!/bin/bash
# Checks the judge itself: good designs must be ACCEPTED, bad ones REJECTED for the
# right reason. Also runs the trusted prover directly (skipping the lint stage) to
# show that it rejects cheating and loops on its own.
cd "$(dirname "$0")/.."
fails=0

expect() {   # expect <accept|reject> <file> <text that must appear> [problem]
    out=$(python3 judge.py --problem "${4:-mac4}" "$2" 2>&1); code=$?
    if [ "$1" = accept ] && [ $code -eq 0 ] && grep -q -- "$3" <<<"$out"; then ok=1
    elif [ "$1" = reject ] && [ $code -ne 0 ] && grep -q -- "$3" <<<"$out"; then ok=1
    else ok=0; fi
    if [ $ok = 1 ]; then printf "  ok    %-8s %s\n" "$1" "$2"
    else printf "  WRONG %-8s %s\n%s\n" "$1" "$2" "$out"; fails=$((fails+1)); fi
}

prover_rejects() {   # prover_rejects <file> <text>: the trusted prover alone, no lint
    out=$(python3 ../ternary-step2/prove.py mac --w 2 --a 6 --candidate "$1" --top tmac_cand 2>&1); code=$?
    if [ $code -ne 0 ] && grep -q -- "$2" <<<"$out"; then printf "  ok    prover   %s\n" "$1"
    else printf "  WRONG prover   %s\n%s\n" "$1" "$out"; fails=$((fails+1)); fi
}

echo "Judge:"
expect accept designs/baseline_tree.v  "delay 23, area 84"
expect accept designs/narrow_tree.v    "delay 23, area 40"
expect reject tests/bad_wrong.v        "counterexample"
expect reject tests/bad_loop.v         "Combinational loop"
expect reject tests/bad_redefine.v     "already been declared"
expect reject tests/bad_behavioral.v   "Unsupported logic"
expect reject tests/bad_fixed.v        "parameter"
expect accept tests/ok_unconnected.v   "delay 23, area 84"
expect reject tests/bad_floating.v     "floating"
echo "TDL programs (compiled to Verilog, then judged the same way):"
expect accept designs/baseline_chain.tdl "delay 24, area 90"
expect accept designs/narrow_tree.tdl    "delay 23, area 40"
expect accept designs/csa_tree.tdl       "delay 24, area 42"
expect accept tests/ok_allops.tdl        "PROVEN"
expect reject tests/bad_tdl_wrong.tdl    "counterexample"
expect reject tests/bad_tdl_syntax.tdl   "TDL error"
expect accept tests/ok_zero.tdl          "PROVEN"
expect accept designs/deepseek_best.tdl  "delay 22, area 39"
echo "16-lane dot product (dot16):"
expect accept designs/dot16_chain.tdl  "delay 36, area 336" dot16
expect accept tests/ok_dot_chain.v     "delay 36, area 336" dot16
expect reject tests/bad_dot_weight.v   "multiplied by its own weight" dot16
expect reject tests/bad_dot_dropped.v  "never computed" dot16
expect reject tests/bad_dot_offby1.v   "counterexample" dot16
expect accept designs/dot16_carry_select.tdl "delay 14, area 145" dot16
expect reject tests/bad_sel_swapped.tdl "counterexample" dot16
echo "4x16 tile (tile4x16), with hinted weight blocks:"
expect accept designs/tile4_lut2.tdl   "PROVEN" tile4x16
expect reject tests/bad_tile_lut_swap.tdl "BLOCK PROOF: FAILED" tile4x16
expect reject tests/bad_tile_csel_row3.tdl "row 3's adder network is wrong" tile4x16
python3 tests/tamper_hints.py || fails=$((fails+1))
echo "Hard-wired real BitNet layer (hw16):"
# chip numbers vary ~10% between runs (synthesis + placement), so check the kind of result
expect accept designs/hw16_pipe.tdl    "pipelined: latency 1, [0-9]* trit registers; real chip (KV260): [0-9]* LUTs" hw16
expect reject tests/bad_pipe_unbalanced.tdl "Unbalanced pipeline" hw16
expect reject tests/bad_hw_sign.tdl    "row 0 gives a wrong result" hw16
expect reject tests/bad_hw_missing.tdl "row 7 gives a wrong result" hw16
expect reject tests/bad_hw_extra.tdl   "row 1 gives a wrong result" hw16
python3 tests/tamper_hw_hints.py || fails=$((fails+1))
python3 tests/tamper_pipe.py || fails=$((fails+1))
python3 tests/tamper_eng.py || fails=$((fails+1))     # engine core: tile prover with registers (18 Nov 2026)
python3 tests/chip_netlist_check.py || fails=$((fails+1))
python3 tests/fsm_crash_check.py || fails=$((fails+1))
python3 tests/kv260_netlist_check.py || fails=$((fails+1))
echo "Trusted prover on its own (no lint stage):"
prover_rejects tests/bad_redefine.v    "Redefining the trusted cells"
prover_rejects tests/bad_loop.v        "Combinational loop"
prover_rejects tests/bad_wrong.v       "counterexample"
prover_rejects tests/bad_floating.v    "floating"

if [ $fails -eq 0 ]; then echo "ALL JUDGE TESTS PASS"; else echo "$fails JUDGE TEST(S) WRONG"; exit 1; fi
