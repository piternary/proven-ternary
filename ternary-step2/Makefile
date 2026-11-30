# Step 2: multi-trit adder and ternary multiply-and-add (MAC) unit
SRC = trit_lib.v tadd_n.v tmac.v

.PHONY: all sim prove big crosscheck bug clean

all: sim prove

# 20,000 random tests each on the adder and the MAC
sim:
	iverilog -g2012 -o sim tb.v $(SRC)
	vvp -n sim

# Every level: cells (bit-exact) -> 24-trit adder -> 4-lane MAC
prove:
	python3 prove.py all

# Bigger sizes, to show the proof scales
big:
	python3 prove.py adder --n 81
	python3 prove.py mac --w 16 --a 40

# Independent check: the slow bit-level method must agree at small sizes
crosscheck:
	python3 bitlevel.py adder 4
	python3 prove.py adder --n 4
	python3 bitlevel.py mac 1 4
	python3 prove.py mac --w 1 --a 4
	-python3 bitlevel.py adder 4 BUG_ADD
	-python3 prove.py adder --n 4 --define BUG_ADD
	-python3 bitlevel.py mac 1 4 BUG_MAC
	-python3 prove.py mac --w 1 --a 4 --define BUG_MAC

# Planted mistakes, one per level plus one in the select cell - every check should FAIL
bug:
	@for b in BUG_CELL BUG_ADD BUG_MAC; do \
	  echo "========== $$b  (about 20 s each: simulation, then proof)"; \
	  iverilog -g2012 -D$$b -o simbug tb.v $(SRC) && vvp -n simbug | grep -E "PASS|FAIL"; \
	  python3 prove.py all --define $$b | grep -E "PROOF: FAILED|^ +[a-z_0-9+]+ = " ; \
	done; \
	echo "========== BUG_SEL  (select cell; the simulation doesn't use it, so proof only)"; \
	python3 prove.py cells --define BUG_SEL | grep -E "PROOF: FAILED"; true

clean:
	rm -f sim simbug
