# Stuck report: the local model failed several times in a row

Paste this into Claude Code and ask for a review of the direction.

## Current best (score 2160 (delay 24 x area 90))

```
# Starting point for the TDL loop: the reference algorithm, adding one product at a time.
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)
r1 = add(acc, p0)
r2 = add(r1, p1)
r3 = add(r2, p2)
r4 = add(r3, p3)
acc_out = r4
```

## Failed attempt 1

```
# Improved design using split and join for better area and delay
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

# Split the accumulator into lower and higher parts
acc_lo = lo(acc, W)
acc_hi = hi(acc, W)

# Add the products into the lower part of the accumulator
r1 = add(acc_lo, p0)
r2 = add(r1, p1)
r3 = add(r2, p2)
r4 = add(r3, p3)

# Handle the carry by adding it to the higher part of the accumulator
carry = hi(r4, 1)
acc_hi = add(acc_hi, carry)

# Join the lower and higher parts back together
acc_out = join(acc_lo, acc_hi)

```

Verdict:

```
TDL error: line 19: 'acc_hi' is already defined (each name once)
```

## Failed attempt 2

```
# Improved design using split and join for better area and delay
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

# Split the accumulator into lower and higher parts
acc_lo = lo(acc, W)
acc_hi = hi(acc, W)

# Add the products into the lower part of the accumulator
r1 = add(acc_lo, p0)
r2 = add(r1, p1)
r3 = add(r2, p2)
r4 = add(r3, p3)

# Handle the carry by adding it to a temporary higher part
carry = hi(r4, 1)
temp_acc_hi = add(acc_hi, carry)

# Join the lower and higher parts back together
acc_out = join(r4, temp_acc_hi)

```

Verdict:

```
STRUCTURAL PROOF: FAILED - counterexample:
         w0 = 0
         w1 = 0
         w2 = 0
         w3 = 1
         x0 = 2
         x1 = 4
         x2 = 4
         x3 = -1
     acc_in = 41
  chain_out = 40
   tree_out = -5
```

## Failed attempt 3

```
# Improved design using CSA for better area and delay
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

# Split the accumulator into lower and higher parts
acc_lo = lo(acc, W)
acc_hi = hi(acc, W)

# Perform CSA to add products and carry
s0, k0 = csa(acc_lo, p0, 0)
s1, k1 = csa(s0, p1, 0)
s2, k2 = csa(s1, p2, 0)
s3, k3 = csa(s2, p3, 0)
s4, k4 = csa(s3, k2, 0)
s5, k5 = csa(s4, k3, 0)
s6, k6 = csa(s5, k4, 0)

# Handle the final carry by adding it to a temporary higher part
temp_acc_hi = add(acc_hi, k6)

# Join the lower and higher parts back together
acc_out = join(s6, temp_acc_hi)

```

Verdict:

```
TDL error: 'k0' (line 12), 'k1' (line 13), 'k5' (line 17) computed but never used. That part of the sum is lost. With csa, BOTH results (s and k) must be used later
```

## Failed attempt 4

```
# Improved design using CSA for better area and delay
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

# Split the accumulator into lower and higher parts
acc_lo = lo(acc, W)
acc_hi = hi(acc, W)

# Perform CSA to add products and carry
s0, k0 = csa(acc_lo, p0, 0)
s1, k1 = csa(s0, p1, 0)
s2, k2 = csa(s1, p2, 0)
s3, k3 = csa(s2, p3, 0)
s4, k4 = csa(s3, k2, 0)
s5, k5 = csa(s4, k3, 0)
s6, k6 = csa(s5, k4, 0)

# Handle the final carry by adding it to a temporary higher part
temp_acc_hi = add(acc_hi, k6)

# Join the lower and higher parts back together
acc_out = join(s6, temp_acc_hi)

```

Verdict:

```
TDL error: 'k0' (line 12), 'k1' (line 13), 'k5' (line 17) computed but never used. That part of the sum is lost. With csa, BOTH results (s and k) must be used later
```

## Failed attempt 5

```
# Improved design using CSA for better area and delay
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

# Split the accumulator into lower and higher parts
acc_lo = lo(acc, W)
acc_hi = hi(acc, W)

# Perform CSA to add products and carry
s0, k0 = csa(acc_lo, p0, 0)
s1, k1 = csa(s0, p1, 0)
s2, k2 = csa(s1, p2, 0)
s3, k3 = csa(s2, p3, 0)
s4, k4 = csa(s3, k2, 0)
s5, k5 = csa(s4, k3, 0)
s6, k6 = csa(s5, k4, 0)

# Handle the final carry by adding it to the temporary higher part
temp_acc_hi = add(acc_hi, k6)

# Join the lower and higher parts back together
acc_out = join(s6, temp_acc_hi)

```

Verdict:

```
TDL error: 'k0' (line 12), 'k1' (line 13), 'k5' (line 17) computed but never used. That part of the sum is lost. With csa, BOTH results (s and k) must be used later
```

