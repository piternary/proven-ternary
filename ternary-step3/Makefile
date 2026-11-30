# Step 3: the AI loop. A local model proposes MAC designs, the prover judges them.
MODEL ?= qwen2.5-coder:7b
ITERS ?= 20

.PHONY: test judge loop clean fpga

# The judge must accept the good designs and reject every bad one (about 1 minute)
test:
	bash tests/run_tests.sh

# Judge one file:  make judge FILE=designs/narrow_tree.v
judge:
	python3 judge.py $(FILE)

# Run the loop:  make loop  /  make loop ITERS=50
loop:
	python3 loop.py --model $(MODEL) --iters $(ITERS)

clean:
	rm -rf runs designs/*.gen.v tests/*.gen.v

# Reality check: synthesize the dot16 designs to FPGA LUTs and compare with the score
fpga:
	python3 fpga_check.py
