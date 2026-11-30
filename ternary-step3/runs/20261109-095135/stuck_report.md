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
# Improved TDL program using carry-save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

s1, k1 = csa(p0, p1, 0)
s2, k2 = csa(p2, p3, 0)

s3, k3 = csa(s1, s2, 0)
k4 = add(k1, k2, 0)
k5 = add(k3, k4, 0)

acc_out = csa(acc, s3, k5)

```

Verdict:

```
TDL error: line 7: '0' is not a valid name
```

## Failed attempt 2

```
# Improved TDL program using carry-save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

s1, k1 = csa(p0, p1, lo(1, 1))
s2, k2 = csa(p2, p3, lo(1, 1))

s3, k3 = csa(s1, s2, lo(1, 1))
k4 = add(k1, k2, lo(1, 1))
k5 = add(k3, k4, lo(1, 1))

acc_out = csa(acc, s3, k5)

```

Verdict:

```
TDL error: line 7: csa takes 3 arguments, got 4
```

## Failed attempt 3

```
# Improved TDL program using carry-save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

s1, k1 = csa(p0, p1, lo(1, 1))
s2, k2 = csa(p2, p3, lo(1, 1))

s3, k3 = csa(s1, s2, k1)
k4 = add(k2, k3, lo(1, 1))

acc_out = csa(acc, s3, k4)

```

Verdict:

```
TDL error: line 7: csa takes 3 arguments, got 4
```

## Failed attempt 4

```
# Improved TDL program using carry-save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

s1, k1 = csa(p0, p1, lo(1, 1))
s2, k2 = csa(p2, p3, lo(1, 1))

s3, k3 = csa(s1, s2, k1)
k4 = add(k2, k3, lo(1, 1))

acc_out = csa(acc, s3, k4)

```

Verdict:

```
TDL error: line 7: csa takes 3 arguments, got 4
```

## Failed attempt 5

```
# Corrected TDL program using carry-save adders
p0 = mul(w0, x0)
p1 = mul(w1, x1)
p2 = mul(w2, x2)
p3 = mul(w3, x3)

s1, k1 = csa(p0, p1, lo(1, 1))
s2, k2 = csa(p2, p3, lo(1, 1))

s3, k3 = csa(s1, s2, k1)
k4 = add(k2, k3, lo(1, 1))

acc_out = csa(acc, s3, k4)

```

Verdict:

```
TDL error: line 7: csa takes 3 arguments, got 4
```

