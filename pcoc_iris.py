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
    th = (np.arctan2(P[..., 1], P[..., 0]) - start) % TAU
    return th / span

def attribute_radii(n, collocate):
    j = np.arange(n)
    circle_idx = (j + 1) // 2 if collocate else j
    return (circle_idx + 1).astype(float)

def pair_forward(A, B, r1, r2):
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    t = B - A
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    lengths = np.where(lengths == 0, 1.0, lengths)
    n /= lengths
    s = np.sum(A * n, axis=1)
    n = np.where(s[:, None] < 0, -n, n)
    d = np.abs(s)
    u = n
    G = r2 * u
    E = r1 * u
    F = E + (G - E) * (d / r2)[:, None]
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

def coc_points(Xn, radii, span, start=0.0):
    return np.stack(
        [value_to_point(Xn[:, j], radii[j], span, start) for j in range(Xn.shape[1])],
        axis=1,
    )

def pcoc_points(Xn, radii, span, start=0.0):
    n = Xn.shape[1]
    pts, flags = [], []
    for j in range(0, n - 1, 2):
        A = value_to_point(Xn[:, j], radii[j], span, start)
        B = value_to_point(Xn[:, j + 1], radii[j + 1], span, start)
        F, sg = pair_forward(A, B, radii[j], radii[j + 1])
        pts.append(F)
        flags.append(sg)
    if n % 2:
        pts.append(value_to_point(Xn[:, -1], radii[-1], span, start))
    return np.stack(pts, axis=1), flags

def pcoc_roundtrip(Xn, radii, span, start=0.0):
    pts, flags = pcoc_points(Xn, radii, span, start)
    err, ok = 0.0, np.ones(len(Xn), bool)
    for k, j in enumerate(range(0, Xn.shape[1] - 1, 2)):
        r1, r2 = radii[j], radii[j + 1]
        for signs, track in ((flags[k], True), ((-1, +1), False)):
            A, B = pair_inverse(pts[:, k], r1, r2, signs)
            xa = point_to_value(A, r1, span, start)
            xb = point_to_value(B, r2, span, start)
            e = np.maximum(np.abs(xa - Xn[:, j]), np.abs(xb - Xn[:, j + 1]))
            e = np.minimum(e, 1 - e)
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
