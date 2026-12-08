#!/usr/bin/env python3

import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

TAU = 2 * np.pi

def minmax(X):
    X = np.asarray(X, float)
    lo, hi = X.min(0), X.max(0)
    return (X - lo) / np.where(hi > lo, hi - lo, 1.0)

def value_to_point(x, radius, span=TAU, start=0.0):
    th = start + np.asarray(x, float) * span
    return radius * np.stack([np.cos(th), np.sin(th)], axis=-1)

def point_to_value(P, radius, span=TAU, start=0.0):
    """Inverse of value_to_point. Works for negative (reversed) spans and
    for any start angle."""
    sgn = 1.0 if span >= 0 else -1.0
    # angle travelled from START in the direction in which values increase
    th = (sgn * (np.arctan2(P[..., 1], P[..., 0]) - start)) % TAU
    # when |span| < 2*pi there is an unused gap; an angle that falls in the far
    # half of the gap is just below the START end of the scale (float noise at x = 0)
    th = np.where(th > (abs(span) + TAU) / 2, th - TAU, th)
    return th / abs(span)

def straight_line_offsets(x, span):
    """Per-circle rotations (radians) that make one case a straight line.

    x: the case's normalised values (one per attribute). Value x_j sits at angle
    start + offset_j + x_j * span on its circle, so choosing offset_j = -x_j * span
    puts every value of the case at the same angle `start`: the case becomes one
    straight radial line from the innermost to the outermost circle.
    The result is the same for CoC and for PCoC (collocated or not), because the
    angle does not depend on the circle's radius."""
    return np.mod(-np.asarray(x, float) * span, TAU)

def attribute_radii(n, collocate):
    j = np.arange(n)
    circle_idx = (j + 1) // 2 if collocate else j
    return (circle_idx + 1).astype(float)

def pair_forward(A, B, r1, r2):
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    # r1, r2: a number (A and B on circles) or one value per row (A, B used as vectors)
    r1 = np.broadcast_to(np.asarray(r1, float), (len(A),))[:, None]
    r2 = np.broadcast_to(np.asarray(r2, float), (len(A),))[:, None]
    t = B - A
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    lengths = np.where(lengths == 0, 1.0, lengths)
    n /= lengths
    s = np.sum(A * n, axis=1)
    # Orient n from C towards the line. If AB passes through C (|s| ~ 0, e.g. equal
    # values in a pair) the perpendicular direction is not unique; keep n as built
    # from AB instead of letting float noise choose, so the result rotates with the data.
    n = np.where(s[:, None] < -1e-9, -n, n)
    d = np.abs(s)
    u = n
    G = r2 * u
    E = r1 * u
    F = E + (G - E) * (d[:, None] / np.where(r2 == 0, 1.0, r2))
    tau = np.stack([-u[:, 1], u[:, 0]], axis=1)
    sA = np.sign(np.sum(A * tau, axis=1))
    sB = np.sign(np.sum(B * tau, axis=1))
    return F, (sA, sB)

def pair_inverse(F, r1, r2, signs=(-1, +1)):
    F = np.atleast_2d(F)
    sA, sB = signs
    cf = np.linalg.norm(F, axis=1)
    safe_cf = np.where(cf == 0, 1.0, cf)
    u = F / safe_cf[:, None]
    G = r2 * u
    inv_r = np.clip((cf - r1) / (r2 - r1), 0, 1)
    D = G * inv_r[:, None]
    d = np.linalg.norm(D, axis=1)
    tau = np.stack([-u[:, 1], u[:, 0]], axis=1)
    hA = np.sqrt(np.maximum(r1**2 - d**2, 0))
    hB = np.sqrt(np.maximum(r2**2 - d**2, 0))
    A = D + (np.asarray(sA)[..., None] * hA[:, None]) * tau
    B = D + (np.asarray(sB)[..., None] * hB[:, None]) * tau
    return A, B

def per_attribute(start, n):
    """`start` may be one angle (all circles) or one angle per attribute."""
    return np.broadcast_to(np.asarray(start, float), (n,))

def coc_points(Xn, radii, span, start=0.0):
    """start: scalar, or one start angle per attribute (each circle rotated on its own)."""
    st = per_attribute(start, Xn.shape[1])
    return np.stack(
        [value_to_point(Xn[:, j], radii[j], span, st[j]) for j in range(Xn.shape[1])],
        axis=1,
    )

def pcoc_points(Xn, radii, span, start=0.0):
    n = Xn.shape[1]
    st = per_attribute(start, n)
    pts, flags = [], []
    for j in range(0, n - 1, 2):
        A = value_to_point(Xn[:, j], radii[j], span, st[j])
        B = value_to_point(Xn[:, j + 1], radii[j + 1], span, st[j + 1])
        F, sg = pair_forward(A, B, radii[j], radii[j + 1])
        pts.append(F)
        flags.append(sg)
    if n % 2:
        pts.append(value_to_point(Xn[:, -1], radii[-1], span, st[-1]))
    return np.stack(pts, axis=1), flags

def pcoc_reduce(pts):
    """Run Algorithm 1 again on 2-D points (N, m, 2) -> (N, ceil(m/2), 2).

    The points are no longer on circles, so each one is taken as a vector and
    its own distance from the centre C is the radius used for it: for a pair
    (P, Q), r1 = |CP| and r2 = |CQ|. An odd leftover point is carried over.

    NOT lossless: a pair of points has 4 coordinates, the result only 2."""
    N, m, _ = pts.shape
    out = []
    for j in range(0, m - 1, 2):
        P, Q = pts[:, j], pts[:, j + 1]
        F, _ = pair_forward(P, Q, np.linalg.norm(P, axis=1), np.linalg.norm(Q, axis=1))
        out.append(F)
    if m % 2:
        out.append(pts[:, -1])
    return np.stack(out, axis=1)

def pcoc_levels(pts):
    """Keep pairing until one point per case is left.
    Returns [pts, pairing 1, pairing 2, ...]; the last entry has shape (N, 1, 2)."""
    levels = [pts]
    while levels[-1].shape[1] > 1:
        levels.append(pcoc_reduce(levels[-1]))
    return levels

def pcoc_roundtrip(Xn, radii, span, start=0.0):
    pts, flags = pcoc_points(Xn, radii, span, start)
    st = per_attribute(start, Xn.shape[1])
    err, ok = 0.0, np.ones(len(Xn), bool)
    for k, j in enumerate(range(0, Xn.shape[1] - 1, 2)):
        r1, r2 = radii[j], radii[j + 1]
        for signs, track in ((flags[k], True), ((-1, +1), False)):
            A, B = pair_inverse(pts[:, k], r1, r2, signs)
            xa = point_to_value(A, r1, span, st[j])
            xb = point_to_value(B, r2, span, st[j + 1])
            e = np.maximum(np.abs(xa - Xn[:, j]), np.abs(xb - Xn[:, j + 1]))
            if abs(abs(span) - TAU) < 1e-9:
                # full circle: values 0 and 1 are the same point, so compare circularly
                ea = np.abs(xa - Xn[:, j]);  ea = np.minimum(ea, 1 - ea)
                eb = np.abs(xb - Xn[:, j + 1]);  eb = np.minimum(eb, 1 - eb)
                e = np.maximum(ea, eb)
            if track:
                err = max(err, e.max())
            else:
                ok &= e < 1e-6
    return err, ok.mean()

CLASS_COLORS = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]

def draw_circles(ax, radii, labels):
    for r, lab in zip(radii, labels):
        ax.add_patch(Circle((0, 0), r, fill=False, ec="0.55", lw=1))
        ax.text(
            0, r, lab,
            ha="center", va="center", fontsize=8, color="0.2",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
            zorder=5,
        )
    ax.plot(0, 0, "k+", ms=6)
    m = max(radii) * 1.12
    ax.set_xlim(-m, m)
    ax.set_ylim(-m, m)
    ax.set_aspect("equal")
    ax.axis("off")

def draw_direction_indicator(ax, radii, start_angle, span):
    outer_radius = max(radii)
    marker_radius = outer_radius * 1.045
    start_theta = start_angle
    end_theta = start_angle + span

    start_x = marker_radius * np.cos(start_theta)
    start_y = marker_radius * np.sin(start_theta)
    end_x = marker_radius * np.cos(end_theta)
    end_y = marker_radius * np.sin(end_theta)

    ax.scatter(
        start_x, start_y, s=100, marker="o",
        facecolor="#00CC66", edgecolor="black",
        linewidth=1.4, zorder=20,
    )
    ax.annotate(
        "START", xy=(start_x, start_y), xytext=(8, 5),
        textcoords="offset points", fontsize=9, fontweight="bold",
        color="#008844",
        bbox=dict(
            boxstyle="round,pad=0.20",
            facecolor="white", edgecolor="#00AA55", alpha=0.95,
        ),
        zorder=21,
    )

    ax.scatter(
        end_x, end_y, s=110, marker="X",
        color="#FF3B30", edgecolor="black",
        linewidth=1.1, zorder=20,
    )
    ax.annotate(
        "END", xy=(end_x, end_y), xytext=(8, -16),
        textcoords="offset points", fontsize=9, fontweight="bold",
        color="#CC0000",
        bbox=dict(
            boxstyle="round,pad=0.20",
            facecolor="white", edgecolor="#FF3B30", alpha=0.95,
        ),
        zorder=21,
    )

    direction = 1 if span >= 0 else -1
    arrow_radius = outer_radius * 1.08
    arrow_start_theta = start_theta + direction * 0.18
    arrow_end_theta = start_theta + span * 0.22

    arrow_start = (
        arrow_radius * np.cos(arrow_start_theta),
        arrow_radius * np.sin(arrow_start_theta),
    )
    arrow_end = (
        arrow_radius * np.cos(arrow_end_theta),
        arrow_radius * np.sin(arrow_end_theta),
    )

    connection_style = "arc3,rad=0.30" if span >= 0 else "arc3,rad=-0.30"

    ax.annotate(
        "",
        xy=arrow_end,
        xytext=arrow_start,
        arrowprops=dict(
            arrowstyle="-|>",
            color="black",
            lw=2.2,
            connectionstyle=connection_style,
            mutation_scale=14,
        ),
        zorder=19,
    )

def draw_circle_markers(ax, radii, starts, span, labels=None):
    """Small START (green dot) and END (red x) marker on every attribute's circle,
    plus a short arrow in the direction values increase. Use this instead of
    draw_direction_indicator when circles have different start angles.
    radii, starts: one entry per attribute. labels: optional short text per attribute."""
    starts = per_attribute(starts, len(radii))
    direction = 1 if span >= 0 else -1
    for j, (r, a0) in enumerate(zip(radii, starts)):
        x0, y0 = r * np.cos(a0), r * np.sin(a0)
        a1 = a0 + span
        ax.scatter(x0, y0, s=46, marker="o", facecolor="#00CC66",
                   edgecolor="black", linewidth=1.0, zorder=20)
        ax.scatter(r * np.cos(a1), r * np.sin(a1), s=46, marker="X",
                   color="#FF3B30", edgecolor="black", linewidth=0.8, zorder=20)
        arc_end = a0 + direction * 0.30
        ax.annotate(
            "", xy=(r * np.cos(arc_end), r * np.sin(arc_end)), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4,
                            mutation_scale=9, shrinkA=3, shrinkB=0),
            zorder=19,
        )
        if labels is not None:
            ax.annotate(labels[j], xy=(x0, y0), xytext=(-9, 5),
                        textcoords="offset points", fontsize=7, fontweight="bold",
                        color="#008844", zorder=21)

def draw_cases(
    ax,
    pts,
    y_codes,
    classes,
    highlight=None,
    arrows=False,
    dots=True,
    class_colors=None,
    highlight_color="#FFD700",
):
    if class_colors is None:
        class_colors = CLASS_COLORS

    N, m, _ = pts.shape

    colors = [
        class_colors[c % len(class_colors)]
        for c in y_codes
    ]

    segs = [
        pts[i, k:k + 2]
        for i in range(N)
        for k in range(m - 1)
    ]

    segcol = [
        colors[i]
        for i in range(N)
        for _ in range(m - 1)
    ]

    ax.add_collection(
        LineCollection(
            segs,
            colors=segcol,
            linewidths=0.8,
            alpha=0.55,
            zorder=2,
        )
    )

    if arrows:
        for (p, q), c in zip(segs, segcol):
            ax.annotate(
                "",
                xy=q,
                xytext=p,
                zorder=3,
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=c,
                    lw=0.8,
                    alpha=0.65,
                    mutation_scale=9,
                    shrinkA=0,
                    shrinkB=0,
                ),
            )

    if dots:
        for c_i in np.unique(y_codes):
            P = pts[y_codes == c_i].reshape(-1, 2)
            ax.scatter(
                P[:, 0],
                P[:, 1],
                s=8,
                color=class_colors[c_i % len(class_colors)],
                alpha=0.75,
                zorder=3,
                label=classes[c_i],
            )

    # Highlight only — no inner START/END markers.
    if highlight is not None:
        P = pts[highlight]
        ax.plot(
            P[:, 0],
            P[:, 1],
            "-",
            color=highlight_color,
            lw=6,
            alpha=0.95,
            zorder=6,
        )
        ax.plot(
            P[:, 0],
            P[:, 1],
            "-o",
            color=highlight_color,
            lw=2,
            ms=6,
            zorder=7,
        )

def draw_single_points(ax, final, y_codes, classes, ref_radii, previous=None,
                       highlight=None, class_colors=None, highlight_color="#FFD700"):
    """One dot per case. final: (N, 2). previous: (N, m, 2) points of the level
    before (only used to show the highlighted case's construction).
    ref_radii: circles drawn faintly for orientation only (the points are not on them)."""
    if class_colors is None:
        class_colors = CLASS_COLORS
    for r in ref_radii:
        ax.add_patch(Circle((0, 0), r, fill=False, ec="0.80", lw=0.8, ls=":", zorder=0))
    ax.plot(0, 0, "k+", ms=6)
    for c_i in np.unique(y_codes):
        P = final[y_codes == c_i]
        ax.scatter(P[:, 0], P[:, 1], s=22, color=class_colors[c_i % len(class_colors)],
                   alpha=0.8, zorder=3, label=classes[c_i])
    if highlight is not None:
        if previous is not None:
            Q = previous[highlight]
            ax.plot(Q[:, 0], Q[:, 1], "-", color=highlight_color, lw=3, alpha=0.9, zorder=5)
            ax.scatter(Q[:, 0], Q[:, 1], s=60, facecolor="white", edgecolor="black",
                       linewidth=1.2, zorder=6)
        ax.scatter(final[highlight, 0], final[highlight, 1], s=130, marker="o",
                   facecolor=highlight_color, edgecolor="red", linewidth=2.0, zorder=7)
    m = max(max(ref_radii) * 1.12, np.abs(final).max() * 1.12)
    ax.set_xlim(-m, m)
    ax.set_ylim(-m, m)
    ax.set_aspect("equal")
    ax.axis("off")

def circle_labels(names, collocate):
    n = len(names)
    if not collocate:
        return list(names)

    labs = [names[0]]
    for j in range(1, n, 2):
        labs.append(" / ".join(names[j:j + 2]))
    return labs

def selftest():
    F, _ = pair_forward(
        np.array([[1.0, 0.0]]),
        np.array([[0.0, 2.0]]),
        1.0,
        2.0,
    )
    assert np.allclose(F[0], [1.2944, 0.6472], atol=1e-4)
    A, B = pair_inverse(F, 1.0, 2.0, (-1, +1))
    assert np.allclose(A[0], [1, 0], atol=1e-9)
    assert np.allclose(B[0], [0, 2], atol=1e-9)

if __name__ == "__main__":
    selftest()
    print("self-test OK")
