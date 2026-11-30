import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pcoc_iris import (
    TAU,
    minmax,
    coc_points,
    pcoc_points,
    attribute_radii,
    draw_circles,
    draw_cases,
    draw_direction_indicator,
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

        selected_min, selected_max = st.slider(
            pretty_names[col],
            min_value=col_min,
            max_value=col_max,
            value=(col_min, col_max),
            step=float(step),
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
    ],
)

collocate = st.sidebar.checkbox(
    "Collocate paired circles",
    value=True,
)

rotation_degrees = st.sidebar.slider(
    "Rotate coordinates",
    min_value=0,
    max_value=355,
    value=0,
    step=5,
)

start_angle = np.deg2rad(
    rotation_degrees
)

reverse_direction = st.sidebar.checkbox(
    "Reverse angular direction",
    value=False,
)

span = st.sidebar.slider(
    "Angular Span",
    min_value=4.0,
    max_value=float(TAU),
    value=5.5,
    step=0.1,
)

if reverse_direction:
    span = -span

# IMPORTANT:
# There is intentionally NO coordinate-order reversal.
# The features stay in their original source order.
X_plot = X_filtered
plot_feature_cols = feature_cols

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
        start=start_angle,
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
        highlight=highlight_arg,
        class_colors=custom_colors,
        highlight_color=highlight_color,
    )

    ax.set_title(
        "Concentric Coordinates (CoC)\n"
        f"{number_of_features} points • "
        f"{number_of_features - 1} segments • "
        f"{len(set(radii))} circles per case"
    )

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
        start=start_angle,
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
        highlight=highlight_arg,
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

# ============================================================
# DRAW
# ============================================================

with left_column:
    if display_mode == "Side-by-side":
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(16, 8),
        )

        make_coc_axis(axes[0])
        make_pcoc_axis(axes[1])

        handles, labels = (
            axes[1]
            .get_legend_handles_labels()
        )

        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                ncol=min(
                    len(class_names),
                    4,
                ),
                frameon=False,
            )

        fig.tight_layout(
            rect=(0, 0.06, 1, 1)
        )

    elif display_mode == "CoC only":
        fig, ax = plt.subplots(
            figsize=(10, 10)
        )

        make_coc_axis(ax)

        handles, labels = (
            ax.get_legend_handles_labels()
        )

        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                ncol=min(
                    len(class_names),
                    4,
                ),
                frameon=False,
            )

    else:
        fig, ax = plt.subplots(
            figsize=(10, 10)
        )

        make_pcoc_axis(ax)

        handles, labels = (
            ax.get_legend_handles_labels()
        )

        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                ncol=min(
                    len(class_names),
                    4,
                ),
                frameon=False,
            )

    st.pyplot(
        fig,
        width="stretch",
    )

    plt.close(fig)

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
    f"{pcoc_segments_count} segments per record**."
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
