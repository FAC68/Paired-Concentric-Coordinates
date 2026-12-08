#!/usr/bin/env python3
"""Checks for pcoc_iris.py: construction math, rotation, reversal, round trip.
Run:  python test_pcoc.py [fisher_iris.csv]"""
import sys
import numpy as np
from pcoc_iris import *

rng = np.random.default_rng(0)

def rot(P, a):   # rotate counter-clockwise by a
    c, s = np.cos(a), np.sin(a); return P @ np.array([[c, s], [-s, c]])
def mirror(P, a):  # reflect across the line through the origin at angle a
    c, s = np.cos(2 * a), np.sin(2 * a); return P @ np.array([[c, s], [s, -c]])
def shaped(f, P): return f(P.reshape(-1, 2)).reshape(P.shape)

selftest()

# 1. Algorithm 1 against an independent formula; D is the foot of the perpendicular
N = 20000
t1, t2 = rng.uniform(0, TAU, N), rng.uniform(0, TAU, N)
A = np.c_[np.cos(t1), np.sin(t1)]; B = 2 * np.c_[np.cos(t2), np.sin(t2)]
F, (sA, sB) = pair_forward(A, B, 1., 2.)
t = B - A; n = np.c_[-t[:, 1], t[:, 0]]; n /= np.linalg.norm(n, axis=1, keepdims=True)
s = (A * n).sum(1); n[s < 0] *= -1; d = np.abs(s)
assert np.abs(F - n * (1 + d / 2)[:, None]).max() < 1e-12          # |CF| = r1 + (r2-r1)|CD|/r2, along CD
assert np.abs((n * d[:, None] * t).sum(1)).max() < 1e-12            # CD perpendicular to AB
print("1. Algorithm 1 matches independent formula: OK")

# 2. Algorithm 2 with the stored side flags recovers A,B; all 4 side choices give the same F
A2, B2 = pair_inverse(F, 1., 2., (sA, sB))
assert np.abs(A - A2).max() < 1e-8 and np.abs(B - B2).max() < 1e-8
for sg in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
    a, b = pair_inverse(F[:2000], 1., 2., sg)
    assert np.abs(pair_forward(a, b, 1., 2.)[0] - F[:2000]).max() < 1e-9
print("2. Algorithm 2 inverts with flags; every sign choice maps back to the same F: OK")

# test data: random rows + rows where A,B are collinear with the centre (equal values) + endpoints
X = np.vstack([rng.uniform(0, 1, (300, 4)),
               [[0, 0, 0, 0], [1, 1, 1, 1], [.3, .3, .7, .7], [0, 1, 0, 1]]])
if len(sys.argv) > 1:
    import pandas as pd
    df = pd.read_csv(sys.argv[1])
    X = np.vstack([X, minmax(df.select_dtypes("number").drop(columns=["id"], errors="ignore").values)])

# 3. rotation: start=alpha rigidly rotates all CoC and PCoC points (including degenerate rows)
for col in (False, True):
    r = attribute_radii(4, col)
    for span in (TAU, 5.5, -5.5):
        c0 = coc_points(X, r, span, 0.); p0, _ = pcoc_points(X, r, span, 0.)
        for al in np.deg2rad(np.arange(0, 360, 15)):
            c1 = coc_points(X, r, span, al); p1, _ = pcoc_points(X, r, span, al)
            assert np.abs(c1 - shaped(lambda P: rot(P, al), c0)).max() < 1e-9
            assert np.abs(p1 - shaped(lambda P: rot(P, al), p0)).max() < 1e-6
print("3. rotation is a rigid rotation of CoC and PCoC: OK")

# 4. reversal: span -> -span mirrors the picture across the START axis
# (rows with A,B collinear with the centre are excluded: their F direction is a free choice)
Xg = X[:300]
for col in (False, True):
    r = attribute_radii(4, col)
    for span in (TAU, 5.5, 4.0):
        for st in (0., .9, 2.2):
            cp, cn = coc_points(Xg, r, span, st), coc_points(Xg, r, -span, st)
            pp, _ = pcoc_points(Xg, r, span, st); pn, _ = pcoc_points(Xg, r, -span, st)
            assert np.abs(cn - shaped(lambda P: mirror(P, st), cp)).max() < 1e-9
            assert np.abs(pn - shaped(lambda P: mirror(P, st), pp)).max() < 1e-9
print("4. reversing the direction mirrors CoC and PCoC across the START axis: OK")

# 5. value 0 sits at START, value 1 at START + span
for span in (5.5, -5.5, 4.0):
    for st in (0., 1.3):
        p0 = value_to_point(np.array([0.]), 1., span, st)[0]
        p1 = value_to_point(np.array([1.]), 1., span, st)[0]
        assert np.isclose(np.arctan2(p0[1], p0[0]) % TAU, st % TAU)
        assert np.isclose(np.arctan2(p1[1], p1[0]) % TAU, (st + span) % TAU)
print("5. value 0 at START, value 1 at START+span: OK")

# 6. point_to_value inverts value_to_point for every start and for reversed spans
v = np.array([0., .25, .5, .9, 1.])
for span in (5.5, -5.5, 4., -4., TAU, -TAU):
    for st in np.linspace(0, 6.2, 13):
        e = np.abs(point_to_value(value_to_point(v, 1., span, st), 1., span, st) - v)
        if abs(abs(span) - TAU) < 1e-9: e = np.minimum(e, 1 - e)
        assert e.max() < 1e-9
print("6. point_to_value inverts value_to_point (incl. reversed spans): OK")

# 7. full PCoC round trip: exact with stored flags; the fixed (-,+) guess recovers only a minority
for span in (TAU, 5.5, -5.5):
    for st in (0., 1., 2.5):
        for col in (False, True):
            err, frac = pcoc_roundtrip(X, attribute_radii(4, col), span, st)
            assert err < 1e-6, (span, st, col, err)
print(f"7. round trip with side flags is exact; fixed (-,+) convention recovers only {frac:.0%} of rows: OK")

# 8. rotating each circle individually (one start angle per attribute)
for n_attr in (4, 7):                          # even and odd number of attributes
    Xn = rng.uniform(0, 1, (200, n_attr))
    for col in (False, True):
        r = attribute_radii(n_attr, col)
        for span in (TAU, 5.5, -5.5):
            base = coc_points(Xn, r, span, 0.0)
            pbase, _ = pcoc_points(Xn, r, span, 0.0)
            # (a) an array of equal angles is the same as the scalar start
            same = np.full(n_attr, 0.7)
            assert np.abs(coc_points(Xn, r, span, same) - coc_points(Xn, r, span, 0.7)).max() < 1e-12
            assert np.abs(pcoc_points(Xn, r, span, same)[0] - pcoc_points(Xn, r, span, 0.7)[0]).max() < 1e-12
            # (b) rotating only circle j rotates only that CoC point, about the centre
            for j in range(n_attr):
                st = np.zeros(n_attr); st[j] = 1.1
                c = coc_points(Xn, r, span, st)
                for k in range(n_attr):
                    want = rot(base[:, k], 1.1) if k == j else base[:, k]
                    assert np.abs(c[:, k] - want).max() < 1e-9
                # (c) a PCoC pair that does not contain attribute j is untouched
                p, _ = pcoc_points(Xn, r, span, st)
                for k in range(0, n_attr - 1, 2):
                    if j not in (k, k + 1):
                        assert np.abs(p[:, k // 2] - pbase[:, k // 2]).max() < 1e-9
            # (d) decoding with stored flags is exact when every circle has its own start angle
            st = rng.uniform(0, TAU, n_attr)
            err, _ = pcoc_roundtrip(Xn, r, span, st)
            assert err < 1e-6, (n_attr, col, span, err)
print("8. per-circle rotation: only that circle moves, pairs elsewhere untouched, lossless round trip with flags: OK")


# 9. Algorithm 1 with per-row radii (points used as vectors) agrees with the circle version
A = rng.uniform(-1, 1, (500, 2)); B = rng.uniform(-1, 1, (500, 2))
ra, rb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
F_vec, _ = pair_forward(A, B, ra, rb)
for i in range(0, 500, 50):                      # one row at a time, scalar radii
    Fi, _ = pair_forward(A[i:i + 1], B[i:i + 1], ra[i], rb[i])
    assert np.abs(Fi[0] - F_vec[i]).max() < 1e-12
t = 1.0 + rng.uniform(0, 1, 200); A = np.c_[t, 0 * t]
assert np.abs(pair_forward(A, A + [0, 1.0], 1., 2.)[0] - pair_forward(A, A + [0, 1.0], np.ones(200), 2 * np.ones(200))[0]).max() < 1e-12
print("9. pair_forward accepts one radius per row and matches the scalar-radius result: OK")

# 10. third level (pair the PCoC points again): shapes, rotation, reversal
for n_attr in (4, 7, 9):
    Xn = rng.uniform(0, 1, (200, n_attr))
    for col in (False, True):
        r = attribute_radii(n_attr, col)
        for span in (TAU, 5.5):
            p0, _ = pcoc_points(Xn, r, span, 0.0)
            lv = pcoc_levels(p0)
            assert lv[-1].shape == (200, 1, 2) and np.isfinite(lv[-1]).all()
            assert lv[1].shape[1] == (p0.shape[1] + 1) // 2
            f0 = lv[-1][:, 0]
            for al in (0.7, 2.0):                 # global rotation turns the single points rigidly
                pa, _ = pcoc_points(Xn, r, span, al)
                assert np.abs(pcoc_levels(pa)[-1][:, 0] - rot(f0, al)).max() < 1e-6
            for st in (0.0, 0.9):                 # reversing mirrors them across the START axis
                pp, _ = pcoc_points(Xn, r, span, st); pn, _ = pcoc_points(Xn, r, -span, st)
                assert np.abs(pcoc_levels(pn)[-1][:, 0] - mirror(pcoc_levels(pp)[-1][:, 0], st)).max() < 1e-6
print("10. third level: one point per case for 4, 7 and 9 attributes; rotation and reversal behave like the other levels: OK")

# 11. the third level is NOT lossless: two clearly different cases land on the same point
r4 = attribute_radii(4, True)
a = np.array([[0.2, 0.7, 0.4, 0.9]])
b = np.array([[0.268510009444095, 0.252008685530571, 0.80215180800701, 0.472308095363187]])
fa = pcoc_levels(pcoc_points(a, r4, 5.5, 0.0)[0])[-1][0, 0]
fb = pcoc_levels(pcoc_points(b, r4, 5.5, 0.0)[0])[-1][0, 0]
assert np.abs(a - b).max() > 0.4 and np.abs(fa - fb).max() < 1e-9
print("11. third level is not lossless: two cases that differ by up to %.2f in a value share one point: OK" % np.abs(a - b).max())

# 12. automatic straight line: with straight_line_offsets the chosen case is one straight radial
#     line in CoC and in PCoC, for any span, direction, global start and collocation setting
for n_attr in (4, 6):                           # even numbers of attributes (odd: see app note)
    Xn = rng.uniform(0, 1, (30, n_attr))
    for col in (False, True):
        r = attribute_radii(n_attr, col)
        for span in (TAU, 5.5, -5.5):
            for st0 in (0.0, 1.3):
                for i in range(30):
                    off = straight_line_offsets(Xn[i], span)
                    c = coc_points(Xn[i:i + 1], r, span, st0 + off)[0]
                    p, _ = pcoc_points(Xn[i:i + 1], r, span, st0 + off); p = p[0]
                    for P in (c, p):
                        cr = P[:-1, 0] * P[1:, 1] - P[:-1, 1] * P[1:, 0]      # collinear with the centre
                        assert np.abs(cr).max() < 1e-9
                    ang = np.arctan2(c[:, 1], c[:, 0])                         # all CoC points on the ray at angle start
                    assert np.abs(np.angle(np.exp(1j * (ang - st0)))).max() < 1e-9
print("12. automatic straight line: the chosen case is one straight line in CoC and PCoC: OK")

print("\nALL CHECKS PASSED")
