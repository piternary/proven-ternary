# Step 1: balanced ternary adder - simulate and prove
YOSYS ?= yosys
# Newer Yosys (0.36+) stores assertions as $$check cells; lower them for the SAT solver
LOWER := $(shell $(YOSYS) -h chformal 2>/dev/null | grep -q -- -lower && echo 'chformal -lower;')
YOSYS_FLOW = prep -top check; $(LOWER) memory_map; flatten; opt -fast

.PHONY: all sim prove z3 bug clean

all: sim prove z3

sim:
	iverilog -o sim tb_trit_adder.v trit_adder.v
	vvp -n sim

prove:
	$(YOSYS) -p "read_verilog -formal trit_adder.v check.v; $(YOSYS_FLOW); sat -prove-asserts -set-assumes -show-inputs" | sed -n "/Solving problem/,/End of script/p"

z3:
	python3 prove_z3.py

# Same checks on the version with a planted mistake - all should FAIL
bug:
	-iverilog -DBUG -o simbug tb_trit_adder.v trit_adder.v && vvp -n simbug
	-$(YOSYS) -p "read_verilog -formal -DBUG trit_adder.v check.v; $(YOSYS_FLOW); sat -prove-asserts -set-assumes -show-inputs" | sed -n "/Solving problem/,/End of script/p"
	-python3 prove_z3.py --bug

clean:
	rm -f sim simbug *.smt2
