import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import base64
import hashlib
import io
import os
from pathlib import Path

import streamlit.components.v1 as components
from PIL import Image

from pcoc_iris import (
    TAU,
    minmax,
    coc_points,
    pcoc_points,
    attribute_radii,
    draw_circles,
    draw_cases,
    draw_direction_indicator,
    draw_circle_markers,
    pcoc_levels,
    straight_line_offsets,
    draw_single_points,
    circle_labels,
)

# ============================================================
# PAGE SETUP
# ============================================================

st.set_page_config(
    page_title="PCoC Explorer",
    layout="wide"
)

st.title("Paired Concentric Coordinates Explorer")

st.caption(
    "Compare standard Concentric Coordinates (CoC) with "
    "Paired Concentric Coordinates (PCoC) across multiple datasets."
)

# ============================================================
# SLIDERS YOU CAN ALSO TYPE INTO
# ============================================================
# Each control is a slider plus a number box that share one value:
# drag the slider or click the box and type a number.


def decimals_for(step):
    return max(2, int(np.ceil(-np.log10(step))) + 1)


def set_linked(key, value):
    """Set a linked slider/number box from code (for example Reset)."""
    st.session_state[key] = value
    st.session_state[f"{key}__slider"] = value
    st.session_state[f"{key}__input"] = value


def linked_slider(
    label,
    min_value,
    max_value,
    default,
    step,
    key,
    fmt=None,
    disabled=False,
):
    slider_key = f"{key}__slider"
    input_key = f"{key}__input"

    if key not in st.session_state:
        st.session_state[key] = float(default)

    if slider_key not in st.session_state:
        st.session_state[slider_key] = st.session_state[key]

    if input_key not in st.session_state:
        st.session_state[input_key] = st.session_state[key]

    def from_slider():
        value = st.session_state[slider_key]
        st.session_state[key] = value
        st.session_state[input_key] = value

    def from_input():
        value = st.session_state[input_key]

        if value is None:
            return

        st.session_state[key] = value
        st.session_state[slider_key] = value

    st.slider(
        label,
        min_value=float(min_value),
        max_value=float(max_value),
        step=float(step),
        key=slider_key,
        on_change=from_slider,
        disabled=disabled,
    )

    st.number_input(
        f"{label} (type a value)",
        min_value=float(min_value),
        max_value=float(max_value),
        step=float(step),
        format=fmt,
        key=input_key,
        on_change=from_input,
        label_visibility="collapsed",
        disabled=disabled,
    )

    return st.session_state[key]


def linked_range_slider(
    label,
    min_value,
    max_value,
    step,
    key,
):
    slider_key = f"{key}__slider"
    min_key = f"{key}__min"
    max_key = f"{key}__max"
    fmt = f"%.{decimals_for(step)}f"

    if slider_key not in st.session_state:
        st.session_state[slider_key] = (
            float(min_value),
            float(max_value),
        )
        st.session_state[min_key] = float(min_value)
        st.session_state[max_key] = float(max_value)

    def from_slider():
        low, high = st.session_state[slider_key]
        st.session_state[min_key] = low
        st.session_state[max_key] = high

    def from_inputs():
        low = st.session_state[min_key]
        high = st.session_state[max_key]

        if low is None or high is None:
            return

        low, high = min(low, high), max(low, high)

        st.session_state[slider_key] = (low, high)
        st.session_state[min_key] = low
        st.session_state[max_key] = high

    st.slider(
        label,
        min_value=float(min_value),
        max_value=float(max_value),
        step=float(step),
        key=slider_key,
        on_change=from_slider,
    )

    low_column, high_column = st.columns(2)

    low_column.number_input(
        "Min",
        min_value=float(min_value),
        max_value=float(max_value),
        step=float(step),
        format=fmt,
        key=min_key,
        on_change=from_inputs,
    )

    high_column.number_input(
        "Max",
        min_value=float(min_value),
        max_value=float(max_value),
        step=float(step),
        format=fmt,
        key=max_key,
        on_change=from_inputs,
    )

    return st.session_state[slider_key]


# ============================================================
# CLICKABLE PICTURE (browser component)
# ============================================================
# The picture itself is drawn once by matplotlib (without any highlight).
# The component shows it with an invisible clickable layer on top. Clicking a
# line selects that record, and the gold highlight is drawn in the browser,
# so selecting a record never redraws the picture.

pcoc_picture = components.declare_component(
    "pcoc_picture",
    path=str(Path(__file__).parent / "pcoc_picture"),
)

PICTURE_DPI = 100

# ============================================================
# DATASET LOADERS
# ============================================================

SEEDS_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/00236/seeds_dataset.txt"
)

GLASS_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/glass/glass.data"
)


@st.cache_data
def load_iris():
    df = pd.read_csv("fisher_iris.csv")

    feature_cols = [
        "sepal.length",
        "sepal.width",
        "petal.length",
        "petal.width",
    ]

    pretty_names = {
        "sepal.length": "Sepal Length",
        "sepal.width": "Sepal Width",
        "petal.length": "Petal Length",
        "petal.width": "Petal Width",
    }

    return df, feature_cols, pretty_names


@st.cache_data
def load_seeds():
    columns = [
        "Area",
        "Perimeter",
        "Compactness",
        "Kernel Length",
        "Kernel Width",
        "Asymmetry Coefficient",
        "Kernel Groove Length",
        "class",
    ]

    # sep=r"\s+" only parses the whitespace-delimited UCI file.
    # It does not reorder, derive, or alter any source values.
    df = pd.read_csv(
        SEEDS_URL,
        sep=r"\s+",
        header=None,
        names=columns,
        engine="python",
    )

    # Add a display-only row ID. Source rows remain in original order.
    df.insert(
        0,
        "id",
        np.arange(1, len(df) + 1),
    )

    class_names = {
        1: "Kama",
        2: "Rosa",
        3: "Canadian",
    }

    df["class"] = df["class"].map(class_names)

    feature_cols = columns[:-1]

    pretty_names = {
        col: col
        for col in feature_cols
    }

    return df, feature_cols, pretty_names


@st.cache_data
def load_glass():
    columns = [
        "id",
        "RI",
        "Na",
        "Mg",
        "Al",
        "Si",
        "K",
        "Ca",
        "Ba",
        "Fe",
        "class",
    ]

    df = pd.read_csv(
        GLASS_URL,
        header=None,
        names=columns,
    )

    class_names = {
        1: "Building Windows - Float",
        2: "Building Windows - Non-Float",
        3: "Vehicle Windows - Float",
        4: "Vehicle Windows - Non-Float",
        5: "Containers",
        6: "Tableware",
        7: "Headlamps",
    }

    df["class"] = df["class"].map(class_names)

    # Preserve UCI feature order exactly:
    # RI, Na, Mg, Al, Si, K, Ca, Ba, Fe
    feature_cols = [
        "RI",
        "Na",
        "Mg",
        "Al",
        "Si",
        "K",
        "Ca",
        "Ba",
        "Fe",
    ]

    pretty_names = {
        "RI": "Refractive Index",
        "Na": "Sodium",
        "Mg": "Magnesium",
        "Al": "Aluminum",
        "Si": "Silicon",
        "K": "Potassium",
        "Ca": "Calcium",
        "Ba": "Barium",
        "Fe": "Iron",
    }

    return df, feature_cols, pretty_names


# ============================================================
# DATASET SELECTION
# ============================================================

st.sidebar.header("Dataset")

dataset_name = st.sidebar.selectbox(
    "Choose Dataset",
    [
        "Iris — 4 dimensions",
        "Seeds — 7 dimensions",
        "Glass — 9 dimensions",
    ],
)

if dataset_name == "Iris — 4 dimensions":
    df, feature_cols, pretty_names = load_iris()

elif dataset_name == "Seeds — 7 dimensions":
    df, feature_cols, pretty_names = load_seeds()

else:
    df, feature_cols, pretty_names = load_glass()


class_col = "class"

# ============================================================
# NORMALIZE ONLY FOR PLOTTING
# ============================================================

# Source rows, values, and feature order are untouched.
# Min-max normalization is only the coordinate mapping step.
X_all = minmax(
    df[feature_cols].values
)

class_cat = df[class_col].astype("category")

class_names = list(
    class_cat.cat.categories
)

class_codes_all = (
    class_cat.cat.codes.to_numpy()
)

dimension_count = len(feature_cols)
record_count = len(df)

coc_points_count = dimension_count
coc_segments_count = max(dimension_count - 1, 0)

pcoc_points_count = int(
    np.ceil(dimension_count / 2)
)

pcoc_segments_count = max(
    pcoc_points_count - 1,
    0
)

st.sidebar.caption(
    f"{record_count} records • {dimension_count} dimensions"
)

# ============================================================
# FILTERS
# ============================================================

st.sidebar.divider()
st.sidebar.header("Filters")

selected_classes = st.sidebar.multiselect(
    "Classes",
    class_names,
    default=class_names,
)

mask = df[class_col].isin(
    selected_classes
).to_numpy(copy=True)

with st.sidebar.expander(
    "Attribute Ranges",
    expanded=False,
):
    for col in feature_cols:
        col_min = float(df[col].min())
        col_max = float(df[col].max())

        difference = col_max - col_min

        if difference <= 0:
            continue

        if difference <= 1:
            step = max(
                difference / 100,
                0.0001,
            )
        elif difference <= 20:
            step = 0.1
        else:
            step = max(
                difference / 100,
                0.1,
            )

        selected_min, selected_max = linked_range_slider(
            pretty_names[col],
            col_min,
            col_max,
            step,
            key=f"range_{dataset_name}_{col}",
        )

        mask &= df[col].between(
            selected_min,
            selected_max,
        ).to_numpy()

# ============================================================
# APPLY FILTERS
# ============================================================

filtered_positions = np.flatnonzero(mask)

if len(filtered_positions) == 0:
    st.warning(
        "No records match the current filters."
    )
    st.stop()

filtered_df = df.iloc[
    filtered_positions
].copy()

X_filtered = X_all[
    filtered_positions
]

y_filtered = class_codes_all[
    filtered_positions
]

# ============================================================
# VISUALIZATION CONTROLS
# ============================================================

st.sidebar.divider()
st.sidebar.header("Visualization Controls")

display_mode = st.sidebar.radio(
    "Visualization",
    [
        "Side-by-side",
        "CoC only",
        "PCoC only",
        "Single point (3rd level)",
        "All three levels",
    ],
)

collocate = st.sidebar.checkbox(
    "Collocate paired circles",
    value=True,
)

with st.sidebar:
    rotation_degrees = linked_slider(
        "Rotate coordinates",
        0,
        360,
        0,
        5,
        key="rotation_degrees",
        fmt="%.2f",
    )

start_angle = np.deg2rad(
    rotation_degrees
)

reverse_direction = st.sidebar.checkbox(
    "Reverse angular direction",
    value=False,
)

with st.sidebar:
    span = linked_slider(
        "Angular Span",
        4.0,
        float(TAU),
        5.5,
        0.1,
        key="angular_span",
        fmt="%.3f",
    )

if reverse_direction:
    span = -span

# IMPORTANT:
# There is intentionally NO coordinate-order reversal.
# The features stay in their original source order.
X_plot = X_filtered
plot_feature_cols = feature_cols

# ------------------------------------------------------------
# Rotate each circle individually
# ------------------------------------------------------------
# Each attribute's circle gets its own extra start angle on top of the
# global rotation. Attributes that share a circle in collocated PCoC
# (X2 and X3, ...) keep their own start angle on that shared circle.

circle_rotation_keys = [
    f"circle_rotation_{dataset_name}_{col}"
    for col in feature_cols
]


def reset_circle_rotations(keys):
    for key in keys:
        set_linked(key, 0.0)


def sync_highlight_from_align():
    # Choosing the case to straighten also selects it as the highlighted record.
    st.session_state["highlight_row_id"] = st.session_state["align_case_id"]


filtered_ids = filtered_df["id"].astype(int).tolist()

aligned_record_id = None

with st.sidebar.expander(
    "Rotate each circle individually",
    expanded=False,
):
    st.caption(
        "Extra rotation for each attribute's circle, added to "
        "'Rotate coordinates'. Green dots mark where each scale starts."
    )

    auto_align = st.checkbox(
        "Automatically make one case a straight line",
        value=False,
        key="auto_align",
        help=(
            "Moves every circle's slider so that all values of the chosen "
            "case sit on one ray from the center. The chosen case is also "
            "the highlighted record. Turn it off to keep those values and "
            "adjust them by hand."
        ),
    )

    if auto_align:
        # The straight-line case and the highlighted record are one and the
        # same: start from the current highlighted record.
        current_id = st.session_state.get(
            "highlight_row_id",
            filtered_ids[0],
        )

        if current_id not in filtered_ids:
            current_id = filtered_ids[0]

        st.session_state["align_case_id"] = current_id

        aligned_record_id = st.selectbox(
            "Case to make straight (also highlighted)",
            filtered_ids,
            key="align_case_id",
            on_change=sync_highlight_from_align,
        )

        # Move the sliders to the rotations that make this case straight.
        target_degrees = np.rad2deg(
            straight_line_offsets(
                X_plot[filtered_ids.index(aligned_record_id)],
                span,
            )
        )

        for key, value in zip(
            circle_rotation_keys,
            target_degrees,
        ):
            set_linked(key, float(value))

        st.caption(
            "The sliders below follow this case. Turn the option off to "
            "keep their values and edit them."
        )

    circle_offsets_deg = []

    for index, col in enumerate(feature_cols):
        circle_offsets_deg.append(
            linked_slider(
                f"X{index + 1}: {pretty_names[col]}",
                0,
                360,
                0,
                5,
                key=circle_rotation_keys[index],
                fmt="%.2f",
                disabled=auto_align,
            )
        )

    st.button(
        "Reset circle rotations",
        on_click=reset_circle_rotations,
        args=(circle_rotation_keys,),
        disabled=auto_align,
    )

circle_offsets = np.deg2rad(
    np.array(circle_offsets_deg, dtype=float)
)

# One start angle per attribute (global rotation + that circle's own rotation).
attribute_starts = start_angle + circle_offsets

circles_rotated_individually = any(
    offset != 0
    for offset in circle_offsets_deg
)

marker_labels = [
    f"X{index + 1}"
    for index in range(len(feature_cols))
]

# ============================================================
# CLASS COLORS
# ============================================================

st.sidebar.divider()
st.sidebar.subheader("Class Colors")

default_colors = [
    "#1f77b4",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
]

custom_colors = []

for index, class_name in enumerate(
    class_names
):
    custom_colors.append(
        st.sidebar.color_picker(
            class_name,
            default_colors[
                index % len(default_colors)
            ],
        )
    )

highlight_color = st.sidebar.color_picker(
    "Highlighted Line",
    "#FFD700",
)

# ============================================================
# LINE HIGHLIGHTING
# ============================================================

st.sidebar.divider()
st.sidebar.subheader("Line Highlighting")

enable_highlight = st.sidebar.checkbox(
    "Highlight selected record",
    value=True,
)

selected_id = st.sidebar.selectbox(
    "Highlight Row ID",
    filtered_df["id"].astype(int).tolist(),
    key="highlight_row_id",
)

highlight_matches = np.flatnonzero(
    filtered_df["id"].to_numpy()
    == selected_id
)

highlight_local = int(
    highlight_matches[0]
)

highlight_arg = (
    highlight_local
    if enable_highlight
    else None
)

selected_record = filtered_df.iloc[
    highlight_local
]

# ============================================================
# PAGE LAYOUT
# ============================================================

left_column, right_column = st.columns(
    [4, 1]
)

with right_column:
    st.subheader("Selected Record")

    st.metric(
        "Row ID",
        int(selected_record["id"]),
    )

    st.write(
        f"**Class:** {selected_record[class_col]}"
    )

    st.write(
        f"**Dataset:** {dataset_name.split(' — ')[0]}"
    )

    st.write(
        f"**Dimensions:** {dimension_count}"
    )

    st.write(
        f"**Visible Records:** "
        f"{len(filtered_df)} / {len(df)}"
    )

    with st.expander(
        "Show Values",
        expanded=False,
    ):
        for col in feature_cols:
            st.write(
                f"**{pretty_names[col]}:** "
                f"{selected_record[col]}"
            )

# ============================================================
# COC
# ============================================================

def make_coc_axis(ax):
    number_of_features = X_plot.shape[1]

    radii = attribute_radii(
        number_of_features,
        collocate=False,
    )

    points = coc_points(
        X_plot,
        radii,
        span,
        start=attribute_starts,
    )

    labels = [
        pretty_names[col]
        for col in plot_feature_cols
    ]

    draw_circles(
        ax,
        sorted(set(radii)),
        circle_labels(
            labels,
            False,
        ),
    )

    if circles_rotated_individually:
        draw_circle_markers(
            ax,
            radii,
            attribute_starts,
            span,
            labels=marker_labels,
        )
    else:
        draw_direction_indicator(
            ax,
            radii,
            start_angle,
            span,
        )

    draw_cases(
        ax,
        points,
        y_filtered,
        class_names,
        highlight=None,
        class_colors=custom_colors,
        highlight_color=highlight_color,
    )

    ax.set_title(
        "Concentric Coordinates (CoC)\n"
        f"{number_of_features} points • "
        f"{number_of_features - 1} segments • "
        f"{len(set(radii))} circles per case"
    )

    return points

# ============================================================
# PCOC
# ============================================================

def make_pcoc_axis(ax):
    number_of_features = X_plot.shape[1]

    radii = attribute_radii(
        number_of_features,
        collocate=collocate,
    )

    points, _ = pcoc_points(
        X_plot,
        radii,
        span,
        start=attribute_starts,
    )

    labels = [
        pretty_names[col]
        for col in plot_feature_cols
    ]

    draw_circles(
        ax,
        sorted(set(radii)),
        circle_labels(
            labels,
            collocate,
        ),
    )

    if circles_rotated_individually:
        draw_circle_markers(
            ax,
            radii,
            attribute_starts,
            span,
            labels=marker_labels,
        )
    else:
        draw_direction_indicator(
            ax,
            radii,
            start_angle,
            span,
        )

    draw_cases(
        ax,
        points,
        y_filtered,
        class_names,
        highlight=None,
        arrows=True,
        class_colors=custom_colors,
        highlight_color=highlight_color,
    )

    number_of_points = points.shape[1]

    ax.set_title(
        "Paired Concentric Coordinates (PCoC)\n"
        f"{number_of_points} points • "
        f"{max(number_of_points - 1, 0)} segments • "
        f"{len(set(radii))} circles per case"
    )

    return points

# ============================================================
# THIRD LEVEL: ONE POINT PER CASE
# ============================================================

def make_single_axis(ax):
    """Pair the PCoC points again (Algorithm 1 on their x, y positions)
    until one point per case is left."""
    number_of_features = X_plot.shape[1]

    radii = attribute_radii(
        number_of_features,
        collocate=collocate,
    )

    pcoc_pts, _ = pcoc_points(
        X_plot,
        radii,
        span,
        start=attribute_starts,
    )

    levels = pcoc_levels(pcoc_pts)

    final_points = levels[-1][:, 0]

    pairings = len(levels) - 1

    draw_single_points(
        ax,
        final_points,
        y_filtered,
        class_names,
        sorted(set(radii)),
        previous=levels[-2] if pairings >= 1 else None,
        highlight=None,
        class_colors=custom_colors,
        highlight_color=highlight_color,
    )

    ax.set_title(
        "Third level: one point per case\n"
        f"{number_of_features} values → 1 point "
        f"({pairings} extra pairing step{'s' if pairings != 1 else ''})"
    )

    return (
        final_points,
        levels[-2] if pairings >= 1 else None,
    )

# ============================================================
# DRAW
# ============================================================

def build_picture():
    """Draw the figure WITHOUT a highlight and measure where every record's
    line ended up in the image, so the browser can make the lines clickable."""
    panels = []  # (axis, kind, points (N, m, 2), previous level or None)

    def add_coc(axis):
        panels.append((axis, "lines", make_coc_axis(axis), None))

    def add_pcoc(axis):
        panels.append((axis, "lines", make_pcoc_axis(axis), None))

    def add_single(axis):
        final_points, previous = make_single_axis(axis)
        panels.append((axis, "points", final_points[:, None, :], previous))

    tight = False

    if display_mode == "Side-by-side":
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        add_coc(axes[0])
        add_pcoc(axes[1])
        legend_axis = axes[1]
        tight = True

    elif display_mode == "CoC only":
        fig, ax = plt.subplots(figsize=(10, 10))
        add_coc(ax)
        legend_axis = ax

    elif display_mode == "Single point (3rd level)":
        fig, ax = plt.subplots(figsize=(10, 10))
        add_single(ax)
        legend_axis = ax

    elif display_mode == "All three levels":
        fig, axes = plt.subplots(1, 3, figsize=(24, 8.5))
        add_coc(axes[0])
        add_pcoc(axes[1])
        add_single(axes[2])
        legend_axis = axes[2]
        tight = True

    else:
        fig, ax = plt.subplots(figsize=(10, 10))
        add_pcoc(ax)
        legend_axis = ax

    handles, labels = legend_axis.get_legend_handles_labels()

    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(len(class_names), 4),
            frameon=False,
        )

    if tight:
        fig.tight_layout(rect=(0, 0.06, 1, 1))

    # Fix the resolution, draw once, then convert every point from data
    # coordinates to pixel coordinates of the saved image.
    fig.set_dpi(PICTURE_DPI)
    fig.canvas.draw()

    # Save with a tight crop (so titles and the legend are never cut off) and
    # remember where that crop starts, to convert points to image pixels.
    pad_inches = 0.1

    crop = fig.get_tightbbox(
        fig.canvas.get_renderer()
    ).padded(pad_inches)

    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=PICTURE_DPI,
        bbox_inches="tight",
        pad_inches=pad_inches,
    )

    image = Image.open(buffer).convert("RGB")
    width_px, height_px = image.size

    # 256 colors look the same here and make the file about 3x smaller.
    small = io.BytesIO()
    image.quantize(
        colors=256,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    ).save(small, format="PNG", optimize=True)

    def to_pixels(axis, points):
        flat = points.reshape(-1, 2)
        display = axis.transData.transform(flat)
        display[:, 0] -= crop.x0 * PICTURE_DPI
        display[:, 1] = height_px - (display[:, 1] - crop.y0 * PICTURE_DPI)
        return display.reshape(points.shape)

    pixel_paths = [
        to_pixels(axis, points)
        for axis, kind, points, previous in panels
    ]

    pixel_previous = [
        None if previous is None else to_pixels(axis, previous)
        for axis, kind, points, previous in panels
    ]

    plt.close(fig)

    record_ids = filtered_df["id"].astype(int).tolist()
    record_labels = filtered_df[class_col].astype(str).tolist()

    records = [
        {
            "id": record_ids[i],
            "label": record_labels[i],
            "paths": [
                np.round(paths[i].ravel(), 1).tolist()
                for paths in pixel_paths
            ],
            "prev": [
                None
                if previous is None
                else np.round(previous[i].ravel(), 1).tolist()
                for previous in pixel_previous
            ],
        }
        for i in range(len(record_ids))
    ]

    return {
        "image": "data:image/png;base64,"
        + base64.b64encode(small.getvalue()).decode("ascii"),
        "width": width_px,
        "height": int(height_px),
        "panels": [
            {"kind": kind}
            for axis, kind, points, previous in panels
        ],
        "records": records,
    }


def picture_signature():
    """Everything that changes how the picture looks. The selected record, the
    highlight and its color are NOT included: they never redraw the picture."""
    digest = hashlib.sha1()

    for part in (
        dataset_name,
        display_mode,
        collocate,
        float(span),
        float(start_angle),
        circles_rotated_individually,
        tuple(custom_colors),
        tuple(class_names),
    ):
        digest.update(repr(part).encode())

    digest.update(filtered_positions.tobytes())
    digest.update(
        np.asarray(attribute_starts, dtype=float).tobytes()
    )

    return digest.hexdigest()


def select_from_picture():
    """A line was clicked in the picture: make it the selected record."""
    value = st.session_state.get("picture")

    if value and "id" in value:
        st.session_state["highlight_row_id"] = int(value["id"])


with left_column:
    signature = picture_signature()

    cached = st.session_state.get("picture_cache")

    if cached is not None and cached[0] == signature:
        picture = cached[1]
    else:
        picture = build_picture()
        st.session_state["picture_cache"] = (signature, picture)

        if os.environ.get("PCOC_DEBUG"):
            print("PICTURE REDRAWN", flush=True)

    pcoc_picture(
        image=picture["image"],
        width=picture["width"],
        height=picture["height"],
        dpi=PICTURE_DPI,
        panels=picture["panels"],
        records=picture["records"],
        signature=signature,
        selected_id=int(selected_id),
        highlight=bool(enable_highlight),
        highlight_color=highlight_color,
        key="picture",
        default=None,
        on_change=select_from_picture,
    )

    st.caption(
        "Click any line (or point) in the picture to select that record."
    )

    if display_mode in (
        "Single point (3rd level)",
        "All three levels",
    ):
        st.info(
            "Third level: the two PCoC points of each case are paired again "
            "with Algorithm 1, using their x, y positions as vectors (each "
            "point's distance from the center is its radius). This is not "
            "lossless: a case with several values ends up as one point with "
            "only 2 coordinates, so different cases can land on the same "
            "point. The faint dotted circles are for orientation only. "
            "For the highlighted case, the white dots and gold line are its "
            "points from the level before."
        )

    if aligned_record_id is not None:
        st.success(
            f"Record {aligned_record_id} is a straight line: all of its "
            "values sit on one ray from the center in CoC, and the same "
            "rotations keep it on one line in PCoC (its A and B points lie "
            "on one line through the center, the special case where F is "
            "placed 90° from that line). Other records show how they differ "
            "from it."
        )

        if dimension_count % 2:
            st.warning(
                "This dataset has an odd number of attributes. The last, "
                "unpaired attribute is drawn as an ordinary point in PCoC, "
                "so the PCoC line is not straight there."
            )

    if circles_rotated_individually:
        st.caption(
            "Circles are rotated individually. Green dot = value 0 (start) of "
            "that attribute's scale, red X = its end, arrow = direction in which "
            "values increase."
        )

# ============================================================
# COMPLEXITY COMPARISON
# ============================================================

st.subheader(
    "CoC vs. PCoC Complexity"
)

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric(
        "Dimensions",
        dimension_count,
    )

with m2:
    st.metric(
        "CoC Points",
        coc_points_count,
    )

with m3:
    st.metric(
        "PCoC Points",
        pcoc_points_count,
    )

with m4:
    st.metric(
        "Segments",
        f"{coc_segments_count} → "
        f"{pcoc_segments_count}",
    )

st.write(
    f"With **{dimension_count} dimensions**, "
    f"CoC uses **{coc_points_count} points and "
    f"{coc_segments_count} segments per record**. "
    f"PCoC uses **{pcoc_points_count} points and "
    f"{pcoc_segments_count} segments per record**. "
    "Pairing the PCoC points again (third level) leaves **1 point and "
    "0 segments per record**, but that step is not lossless."
)

st.info(
    "The original row order, feature values, and feature order are preserved. "
    "Min-max normalization is used only to map attributes with different "
    "numeric scales onto the concentric-coordinate display."
)

# ============================================================
# ORIGINAL DATA TABLE
# ============================================================

with st.expander(
    "Show Original Filtered Data"
):
    st.dataframe(
        filtered_df[
            ["id", class_col] + feature_cols
        ],
        width="stretch",
        hide_index=True,
    )
