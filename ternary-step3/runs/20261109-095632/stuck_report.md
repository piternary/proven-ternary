# Stuck report: the local model failed several times in a row

Paste this into Claude Code and ask for a review of the direction.

## Current best (delay 24, area 90)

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
# Improved TDL program using carry save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

s1, k1 = csa(p0, p1)
s2, k2 = csa(s1, p2)
s3, k3 = csa(s2, p3)

s4, k4 = csa(acc, s3)

acc_out = add(s4, k4)

```

Verdict:

```
TDL error: line 7: csa takes 3 arguments, got 2
```

## Failed attempt 2

```
# Improved TDL program using carry save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

s1, k1 = csa(p0, p1, 0)
s2, k2 = csa(s1, p2, 0)
s3, k3 = csa(s2, p3, 0)

s4, k4 = csa(acc, s3, 0)

acc_out = add(s4, k4)

```

Verdict:

```
STRUCTURAL PROOF: FAILED - counterexample:
         w0 = 1
         w1 = 1
         w2 = -1
         w3 = -1
         x0 = -4
         x1 = -4
         x2 = 4
         x3 = 4
     acc_in = 296
  chain_out = 280
   tree_out = 292
```

## Failed attempt 3

```
# Corrected TDL program using carry save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

s1, k1 = csa(p0, p1, 0)
s2, k2 = csa(s1, p2, 0)
s3, k3 = csa(s2, p3, 0)

s4, k4 = csa(acc, s3, 0)

# Final addition of carry terms
s5, k5 = csa(s4, k4, 0)

acc_out = add(s5, k5)

```

Verdict:

```
STRUCTURAL PROOF: FAILED - counterexample:
         w0 = -1
         w1 = 1
         w2 = -1
         w3 = 1
         x0 = -4
         x1 = 4
         x2 = -4
         x3 = 4
     acc_in = 112
  chain_out = 128
   tree_out = 116
```

## Failed attempt 4

```
# Corrected TDL program using carry save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

s1, k1 = csa(p0, p1, 0)
s2, k2 = csa(s1, p2, 0)
s3, k3 = csa(s2, p3, 0)

s4, k4 = csa(acc, s3, 0)

# Final addition of carry terms
s5, k5 = csa(s4, k4, 0)

acc_out = add(s5, k5)

```

Verdict:

```
STRUCTURAL PROOF: FAILED - counterexample:
         w0 = -1
         w1 = 1
         w2 = -1
         w3 = 1
         x0 = -4
         x1 = 4
         x2 = -4
         x3 = 4
     acc_in = 112
  chain_out = 128
   tree_out = 116
```

## Failed attempt 5

```
# Corrected TDL program using carry save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

s1, k1 = csa(p0, p1, 0)
s2, k2 = csa(s1, p2, 0)
s3, k3 = csa(s2, p3, 0)

s4, k4 = csa(acc, s3, 0)

# Final addition of carry terms
s5, k5 = csa(s4, k4, 0)

acc_out = add(s5, k5)

```

Verdict:

```
STRUCTURAL PROOF: FAILED - counterexample:
         w0 = -1
         w1 = 1
         w2 = -1
         w3 = 1
         x0 = -4
         x1 = 4
         x2 = -4
         x3 = 4
     acc_in = 112
  chain_out = 128
   tree_out = 116
```

