# Stuck report: the local model failed several times in a row

Paste this into Claude Code and ask for a review of the direction.

## Current best (score 12096 (delay 36 x area 336))

```
# Starting point for dot16: add the 16 products one after another, keeping the
# running sum at A trits (the same structure as the reference tdot_chain).
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)
p4 = mul(w4, x4)
p5 = mul(w5, x5)
p6 = mul(w6, x6)
p7 = mul(w7, x7)
p8 = mul(w8, x8)
p9 = mul(w9, x9)
p10 = mul(w10, x10)
p11 = mul(w11, x11)
p12 = mul(w12, x12)
p13 = mul(w13, x13)
p14 = mul(w14, x14)
p15 = mul(w15, x15)
r0 = add(acc, p0)
t0 = lo(r0, A)
r1 = add(t0, p1)
t1 = lo(r1, A)
r2 = add(t1, p2)
t2 = lo(r2, A)
r3 = add(t2, p3)
t3 = lo(r3, A)
r4 = add(t3, p4)
t4 = lo(r4, A)
r5 = add(t4, p5)
t5 = lo(r5, A)
r6 = add(t5, p6)
t6 = lo(r6, A)
r7 = add(t6, p7)
t7 = lo(r7, A)
r8 = add(t7, p8)
t8 = lo(r8, A)
r9 = add(t8, p9)
t9 = lo(r9, A)
r10 = add(t9, p10)
t10 = lo(r10, A)
r11 = add(t10, p11)
t11 = lo(r11, A)
r12 = add(t11, p12)
t12 = lo(r12, A)
r13 = add(t12, p13)
t13 = lo(r13, A)
r14 = add(t13, p14)
t14 = lo(r14, A)
r15 = add(t14, p15)
t15 = lo(r15, A)
acc_out = t15
```

## Failed attempt 1

```
# Improved dot16 using a tree-like structure with carry-save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)
p4 = mul(w4, x4)
p5 = mul(w5, x5)
p6 = mul(w6, x6)
p7 = mul(w7, x7)
p8 = mul(w8, x8)
p9 = mul(w9, x9)
p10 = mul(w10, x10)
p11 = mul(w11, x11)
p12 = mul(w12, x12)
p13 = mul(w13, x13)
p14 = mul(w14, x14)
p15 = mul(w15, x15)

# First level of carry-save adders
s0, k0 = csa(p0, p1)
s1, k1 = csa(p2, p3)
s2, k2 = csa(p4, p5)
s3, k3 = csa(p6, p7)
s4, k4 = csa(p8, p9)
s5, k5 = csa(p10, p11)
s6, k6 = csa(p12, p13)
s7, k7 = csa(p14, p15)

# Second level of carry-save adders
s8, k8 = csa(s0, s1)
s9, k9 = csa(s2, s3)
s10, k10 = csa(s4, s5)
s11, k11 = csa(s6, s7)

# Third level of carry-save adders
s12, k12 = csa(s8, s9)
s13, k13 = csa(s10, s11)

# Fourth level of carry-save adders
s14, k14 = csa(s12, s13)

# Final carry-save adder
s15, k15 = csa(s14, k15)

# Add the carry-over to the result
acc_out = add(s15, k15)

```

Verdict:

```
TDL error: line 43: 'k15' is used before it is defined
```

## Failed attempt 2

```
# Improved dot16 using a tree-like structure with carry-save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)
p4 = mul(w4, x4)
p5 = mul(w5, x5)
p6 = mul(w6, x6)
p7 = mul(w7, x7)
p8 = mul(w8, x8)
p9 = mul(w9, x9)
p10 = mul(w10, x10)
p11 = mul(w11, x11)
p12 = mul(w12, x12)
p13 = mul(w13, x13)
p14 = mul(w14, x14)
p15 = mul(w15, x15)

# First level of carry-save adders
s0, k0 = csa(p0, p1)
s1, k1 = csa(p2, p3)
s2, k2 = csa(p4, p5)
s3, k3 = csa(p6, p7)
s4, k4 = csa(p8, p9)
s5, k5 = csa(p10, p11)
s6, k6 = csa(p12, p13)
s7, k7 = csa(p14, p15)

# Second level of carry-save adders
s8, k8 = csa(s0, s1)
s9, k9 = csa(s2, s3)
s10, k10 = csa(s4, s5)
s11, k11 = csa(s6, s7)

# Third level of carry-save adders
s12, k12 = csa(s8, s9)
s13, k13 = csa(s10, s11)

# Fourth level of carry-save adders
s14, k14 = csa(s12, s13)

# Final carry-save adder
s15, k15 = csa(s14, k15)

# Add the carry-over to the result
acc_out = add(acc, s15, k15)

```

Verdict:

```
TDL error: line 43: 'k15' is used before it is defined
```

## Failed attempt 3

```
# Improved dot16 using a tree-like structure with carry-save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)
p4 = mul(w4, x4)
p5 = mul(w5, x5)
p6 = mul(w6, x6)
p7 = mul(w7, x7)
p8 = mul(w8, x8)
p9 = mul(w9, x9)
p10 = mul(w10, x10)
p11 = mul(w11, x11)
p12 = mul(w12, x12)
p13 = mul(w13, x13)
p14 = mul(w14, x14)
p15 = mul(w15, x15)

# First level of carry-save adders
s0, k0 = csa(p0, p1)
s1, k1 = csa(p2, p3)
s2, k2 = csa(p4, p5)
s3, k3 = csa(p6, p7)
s4, k4 = csa(p8, p9)
s5, k5 = csa(p10, p11)
s6, k6 = csa(p12, p13)
s7, k7 = csa(p14, p15)

# Second level of carry-save adders
s8, k8 = csa(s0, s1)
s9, k9 = csa(s2, s3)
s10, k10 = csa(s4, s5)
s11, k11 = csa(s6, s7)

# Third level of carry-save adders
s12, k12 = csa(s8, s9)
s13, k13 = csa(s10, s11)

# Fourth level of carry-save adders
s14, k14 = csa(s12, s13)

# Final carry-save adder
s15, k15 = csa(s14, k15)

# Add the carry-over to the result
acc_out = add(acc, s15, k15)

```

Verdict:

```
TDL error: line 43: 'k15' is used before it is defined
```

## Failed attempt 4

```
# Improved dot16 using a tree-like structure with carry-save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)
p4 = mul(w4, x4)
p5 = mul(w5, x5)
p6 = mul(w6, x6)
p7 = mul(w7, x7)
p8 = mul(w8, x8)
p9 = mul(w9, x9)
p10 = mul(w10, x10)
p11 = mul(w11, x11)
p12 = mul(w12, x12)
p13 = mul(w13, x13)
p14 = mul(w14, x14)
p15 = mul(w15, x15)

# First level of carry-save adders
s0, k0 = csa(p0, p1)
s1, k1 = csa(p2, p3)
s2, k2 = csa(p4, p5)
s3, k3 = csa(p6, p7)
s4, k4 = csa(p8, p9)
s5, k5 = csa(p10, p11)
s6, k6 = csa(p12, p13)
s7, k7 = csa(p14, p15)

# Second level of carry-save adders
s8, k8 = csa(s0, s1)
s9, k9 = csa(s2, s3)
s10, k10 = csa(s4, s5)
s11, k11 = csa(s6, s7)

# Third level of carry-save adders
s12, k12 = csa(s8, s9)
s13, k13 = csa(s10, s11)

# Fourth level of carry-save adders
s14, k14 = csa(s12, s13)

# Fifth level of carry-save adders
s15, k15 = csa(s14, k14)

# Add the carry-over to the result
acc_out = add(acc, s15, k15)

```

Verdict:

```
TDL error: line 46: the carry-in (third argument of add) must be a 1-trit value, but 'k15' is (4, 6, 8) trits at the test sizes
```

## Failed attempt 5

```
# Improved dot16 using a tree-like structure with carry-save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)
p4 = mul(w4, x4)
p5 = mul(w5, x5)
p6 = mul(w6, x6)
p7 = mul(w7, x7)
p8 = mul(w8, x8)
p9 = mul(w9, x9)
p10 = mul(w10, x10)
p11 = mul(w11, x11)
p12 = mul(w12, x12)
p13 = mul(w13, x13)
p14 = mul(w14, x14)
p15 = mul(w15, x15)

# First level of carry-save adders
s0, k0 = csa(p0, p1)
s1, k1 = csa(p2, p3)
s2, k2 = csa(p4, p5)
s3, k3 = csa(p6, p7)
s4, k4 = csa(p8, p9)
s5, k5 = csa(p10, p11)
s6, k6 = csa(p12, p13)
s7, k7 = csa(p14, p15)

# Second level of carry-save adders
s8, k8 = csa(s0, s1)
s9, k9 = csa(s2, s3)
s10, k10 = csa(s4, s5)
s11, k11 = csa(s6, s7)

# Third level of carry-save adders
s12, k12 = csa(s8, s9)
s13, k13 = csa(s10, s11)

# Fourth level of carry-save adders
s14, k14 = csa(s12, s13)

# Fifth level of carry-save adders
s15, k15 = csa(s14, k14)

# Split k15 into carry and sum
carry, sum = csa(k15, 0)

# Add the carry-over to the result
acc_out = add(acc, s15, carry)

```

Verdict:

```
TDL error: line 49: the carry-in (third argument of add) must be a 1-trit value, but 'carry' is (4, 6, 8) trits at the test sizes
```

