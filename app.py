# app.py
# VizLearn: Interactive Guide to Data Visualization (Dash + Plotly + Bootstrap Minty)
# Run: python app.py  (then open http://127.0.0.1:8050)

import numpy as np
import pandas as pd

import dash
from dash import dcc, html, Input, Output, State, callback, no_update
import dash_bootstrap_components as dbc

import plotly.express as px
import plotly.graph_objects as go


# -----------------------------
# Data Loading
# -----------------------------
def load_penguins():
    try:
        df = px.data.penguins()
        if df is None or df.empty:
            raise ValueError("px.data.penguins() returned empty")
        return df
    except Exception:
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
        return pd.read_csv(url)


def load_diamonds():
    # Prefer px.data.diamonds() if it exists in your Plotly version; else fall back to ggplot2 repo CSV.
    if hasattr(px.data, "diamonds"):
        try:
            df = px.data.diamonds()
            if df is not None and not df.empty:
                return df
        except Exception:
            pass
    url = "https://raw.githubusercontent.com/tidyverse/ggplot2/main/data-raw/diamonds.csv"
    return pd.read_csv(url)


penguins = load_penguins()
gapminder = px.data.gapminder()
tips = px.data.tips()
iris = px.data.iris()
diamonds = load_diamonds()
mtcars = pd.read_csv('https://raw.githubusercontent.com/plotly/datasets/master/mtcars.csv')

DATASETS = {
    "Penguins": penguins,
    "Gapminder": gapminder,
    "Tips": tips,
    "Iris": iris,
    "Diamonds": diamonds,
    "mtcars": mtcars,
}


def col_types(df: pd.DataFrame):
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric = df.columns.difference(numeric).tolist()
    return numeric, non_numeric


def safe_dropna(df, cols):
    cols = [c for c in cols if c in df.columns]
    return df.dropna(subset=cols) if cols else df


# -----------------------------
# Helper: Standardized Chart UI
# -----------------------------
def create_chart_layout(id_prefix, title, description, usage_bullets, control_components):
    """
    Returns a dbc.Row with:
      - Left (w=3): controls + About + Code
      - Right (w=9): title + graph
    """
    controls_card = dbc.Card(
        dbc.CardBody(
            [
                html.Div(control_components),
                html.Hr(),
                dbc.Accordion(
                    [
                        dbc.AccordionItem(
                            [
                                html.P(description, className="mb-2"),
                                html.Ul([html.Li(b) for b in usage_bullets]),
                            ],
                            title="📖 About this Plot",
                        ),
                        dbc.AccordionItem(
                            [
                                dcc.Clipboard(
                                    target_id=f"{id_prefix}-code",
                                    title="Copy code",
                                    style={
                                        "float": "right",
                                        "cursor": "pointer",
                                        "fontSize": 18,
                                        "padding": "4px 8px",
                                    },
                                ),
                                dcc.Markdown(
                                    id=f"{id_prefix}-code",
                                    children="```python\n# Code will appear here\n```",
                                    style={"whiteSpace": "pre-wrap"},
                                ),
                            ],
                            title="💻 Code",
                        ),
                    ],
                    start_collapsed=False,
                    flush=True,
                ),
            ]
        ),
        className="shadow-sm",
    )

    plot_card = dbc.Card(
        dbc.CardBody(
            [
                html.H3(title, className="mb-3"),
                dcc.Graph(id=f"{id_prefix}-plot", config={"displayModeBar": True}),
                html.Div(id=f"{id_prefix}-desc", className="mt-3"),
            ]
        ),
        className="shadow-sm",
    )

    return dbc.Row(
        [
            dbc.Col(controls_card, width=12, lg=3, className="mb-3"),
            dbc.Col(plot_card, width=12, lg=9, className="mb-3"),
        ],
        className="g-3",
    )


# -----------------------------
# App Setup
# -----------------------------
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.MINTY],
    suppress_callback_exceptions=True,
    title="VizLearn",
)
server = app.server


# -----------------------------
# Global UI Pieces
# -----------------------------
navbar = dbc.NavbarSimple(
    brand="✨ VizLearn | Python Dash Data Viz",
    color="primary",
    dark=True,
    fluid=True,
    children=[
        dbc.NavItem(
            dbc.Switch(
                id="dark-mode",
                label="Dark Mode",
                value=False,
                className="ms-2",
            )
        ),
    ],
)

main_tabs = dbc.Tabs(
    id="main-tabs",
    active_tab="tab-welcome",
    children=[
        dbc.Tab(label="🏠 Welcome", tab_id="tab-welcome"),
        dbc.Tab(label="📚 Datasets", tab_id="tab-datasets"),
        dbc.Tab(label="🧩 Categorical Data", tab_id="tab-categorical"),
        dbc.Tab(label="🔢 Discrete Data", tab_id="tab-discrete"),
        dbc.Tab(label="📈 Continuous (1 Var)", tab_id="tab-cont1"),
        dbc.Tab(label="📊 Continuous (2+ Vars)", tab_id="tab-cont2"),
        dbc.Tab(label="🎨 Mixed/Advanced", tab_id="tab-mixed"),
    ],
)


def explore_card(title, subtitle, target_tab_id, button_id, icon="🚀", desc=None):
    return dbc.Card(
        dbc.CardBody(
            [
                html.H4(f"{icon} {title}", className="card-title"),
                html.P(subtitle, className="card-text"),
                html.Small(desc or "", className="text-muted"),
                dbc.Button("Explore", id=button_id, color="success", className="mt-auto"),
            ],
            className="d-flex flex-column",
        ),
        className="shadow-sm h-100",
    )


welcome_layout = dbc.Container(
    [
        dbc.Row(
            dbc.Col(
                [
                    html.H1("VizLearn", className="display-4 fw-bold"),
                    html.P(
                        "An interactive guide to data visualization in Python using Plotly + Dash.",
                        className="lead",
                    ),
                    html.Hr(),
                ],
                width=12,
                className="text-center",
            )
        ),
        dbc.Row(
            [
                dbc.Col(
                    explore_card(
                        "Categorical",
                        "Bar, stacked bar, lollipop, treemap, sunburst, waffle.",
                        "tab-categorical",
                        "btn-go-categorical",
                        icon="🧩",
                        desc="Compare categories and parts-to-whole (counts or sums).",
                    ),
                    md=3,
                    className="mb-3",
                ),
                dbc.Col(
                    explore_card(
                        "Continuous",
                        "1 Var: histogram, violin/raincloud, box, ridgeline. 2+ Vars: scatter, line, trendline, bubble, animated, parallel, 3D, heatmap.",
                        "tab-cont2",
                        "btn-go-continuous",
                        icon="📈",
                        desc="Explore distributions and relationships in numeric variables.",
                    ),
                    md=3,
                    className="mb-3",
                ),
                dbc.Col(
                    explore_card(
                        "Discrete",
                        "ECDF, dot plot, strip plot, count plot.",
                        "tab-discrete",
                        "btn-go-discrete",
                        icon="🔢",
                        desc="Visualize discrete numeric values and their frequencies.",
                    ),
                    md=3,
                    className="mb-3",
                ),
                dbc.Col(
                    explore_card(
                        "Mixed",
                        "Facet grids, heatmaps, sankey, bar race.",
                        "tab-mixed",
                        "btn-go-mixed",
                        icon="🧪",
                        desc="Combine categorical + continuous; advanced layouts and flows.",
                    ),
                    md=3,
                    className="mb-3",
                ),
            ],
            className="g-3",
        ),
        dbc.Row(
            dbc.Col(
                [
                    html.Div(
                        [
                            html.H4("📖 How to use this app:", className="mt-5 mb-3"),
                            dbc.ListGroup(
                                [
                                    dbc.ListGroupItem([
                                        html.Strong("Navigate with tabs: "),
                                        "Use the main navigation tabs at the top to explore different data types and visualization categories."
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Explore visualizations: "),
                                        "Each category (Categorical, Discrete, Continuous, Mixed) contains multiple chart types organized in tabs."
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Interact with controls: "),
                                        "Adjust sliders, dropdowns, and switches in the control panels to see how parameters affect visualizations in real-time."
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Learn from code: "),
                                        "Expand the 'Code' accordion below each chart to see the exact Python/Plotly code used to generate it."
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Understand the data: "),
                                        "Visit the Datasets tab to explore all available datasets, their dimensions, and variable types."
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Learn best practices: "),
                                        "Read the usage tips and guidance notes provided for each visualization type to understand when and how to use them effectively."
                                    ]),
                                ],
                                flush=True,
                            ),
                            html.Div(
                                [
                                    html.H5("✨ Features:", className="mt-4 mb-3"),
                                    dbc.Row(
                                        [
                                            dbc.Col([
                                                html.I(className="bi bi-lightning-charge-fill me-2"),
                                                html.Strong("Interactive charts"),
                                                html.Br(),
                                                html.Small("Hover, zoom, and pan on all visualizations", className="text-muted")
                                            ], md=4, className="mb-3"),
                                            dbc.Col([
                                                html.I(className="bi bi-code-square me-2"),
                                                html.Strong("Live code examples"),
                                                html.Br(),
                                                html.Small("Copy-paste ready Python code", className="text-muted")
                                            ], md=4, className="mb-3"),
                                            dbc.Col([
                                                html.I(className="bi bi-palette-fill me-2"),
                                                html.Strong("Dark mode support"),
                                                html.Br(),
                                                html.Small("Toggle dark mode in the navbar", className="text-muted")
                                            ], md=4, className="mb-3"),
                                        ]
                                    ),
                                ],
                                className="p-3 bg-light rounded"
                            ),
                        ],
                        style={"max-width": "900px", "margin": "0 auto"}
                    )
                ],
                width=12,
            )
        ),
    ],
    fluid=True,
    className="py-4",
)


datasets_layout = dbc.Container(
    [
        html.H2("Datasets", className="mb-3"),
        html.P(
            "VizLearn loads these datasets at startup so every chart stays responsive and reproducible."
        ),
        dbc.Accordion(
            [
                # Alphabetical order: Diamonds, Gapminder, Iris, Penguins, Tips, mtcars
                dbc.AccordionItem(
                    [
                        html.P("Diamond pricing data containing nearly 54,000 diamonds with attributes including carat weight, cut quality, color, clarity, and physical dimensions. Excellent for exploring price determinants and multivariate relationships.", className="text-muted"),
                        html.H6("Dimensions"),
                        html.P(f"{diamonds.shape[0]} rows × {diamonds.shape[1]} columns"),
                        html.H6("Numeric Variables"),
                        html.Code(", ".join(diamonds.select_dtypes(include=[np.number]).columns.tolist())),
                        html.H6("Categorical Variables", className="mt-2"),
                        html.Code(", ".join(diamonds.select_dtypes(exclude=[np.number]).columns.tolist())),
                        html.Hr(),
                        dbc.Table.from_dataframe(diamonds.head(8), striped=True, bordered=False, hover=True),
                    ],
                    title="💎 Diamonds",
                ),
                dbc.AccordionItem(
                    [
                        html.P("Global health and economic data tracking life expectancy, GDP per capita, and population across countries and continents from 1952 to 2007. Ideal for exploring temporal trends and cross-country comparisons.", className="text-muted"),
                        html.H6("Dimensions"),
                        html.P(f"{gapminder.shape[0]} rows × {gapminder.shape[1]} columns"),
                        html.H6("Numeric Variables"),
                        html.Code(", ".join(gapminder.select_dtypes(include=[np.number]).columns.tolist())),
                        html.H6("Categorical Variables", className="mt-2"),
                        html.Code(", ".join(gapminder.select_dtypes(exclude=[np.number]).columns.tolist())),
                        html.Hr(),
                        dbc.Table.from_dataframe(gapminder.head(8), striped=True, bordered=False, hover=True),
                    ],
                    title="🌍 Gapminder",
                ),
                dbc.AccordionItem(
                    [
                        html.P("Classic dataset from Ronald Fisher's 1936 paper featuring measurements of sepal and petal dimensions for three iris flower species (Setosa, Versicolor, Virginica). A foundational dataset in statistics and machine learning.", className="text-muted"),
                        html.H6("Dimensions"),
                        html.P(f"{iris.shape[0]} rows × {iris.shape[1]} columns"),
                        html.H6("Numeric Variables"),
                        html.Code(", ".join(iris.select_dtypes(include=[np.number]).columns.tolist())),
                        html.H6("Categorical Variables", className="mt-2"),
                        html.Code(", ".join(iris.select_dtypes(exclude=[np.number]).columns.tolist())),
                        html.Hr(),
                        dbc.Table.from_dataframe(iris.head(8), striped=True, bordered=False, hover=True),
                    ],
                    title="🌸 Iris",
                ),
                dbc.AccordionItem(
                    [
                        html.P("Data collected from three penguin species (Adelie, Chinstrap, Gentoo) observed on islands in the Palmer Archipelago, Antarctica. Includes measurements of bill dimensions, flipper length, body mass, and sex.", className="text-muted"),
                        html.H6("Dimensions"),
                        html.P(f"{penguins.shape[0]} rows × {penguins.shape[1]} columns"),
                        html.H6("Numeric Variables"),
                        html.Code(", ".join(penguins.select_dtypes(include=[np.number]).columns.tolist())),
                        html.H6("Categorical Variables", className="mt-2"),
                        html.Code(", ".join(penguins.select_dtypes(exclude=[np.number]).columns.tolist())),
                        html.Hr(),
                        dbc.Table.from_dataframe(penguins.head(8), striped=True, bordered=False, hover=True),
                    ],
                    title="🐧 Penguins",
                ),
                dbc.AccordionItem(
                    [
                        html.P("Restaurant tipping data from a single restaurant, recording total bill, tip amount, party size, and customer demographics (sex, smoker status, day of week, meal time). Useful for exploring relationships between categorical and numeric variables.", className="text-muted"),
                        html.H6("Dimensions"),
                        html.P(f"{tips.shape[0]} rows × {tips.shape[1]} columns"),
                        html.H6("Numeric Variables"),
                        html.Code(", ".join(tips.select_dtypes(include=[np.number]).columns.tolist())),
                        html.H6("Categorical Variables", className="mt-2"),
                        html.Code(", ".join(tips.select_dtypes(exclude=[np.number]).columns.tolist())),
                        html.Hr(),
                        dbc.Table.from_dataframe(tips.head(8), striped=True, bordered=False, hover=True),
                    ],
                    title="🍽️ Tips",
                ),
                dbc.AccordionItem(
                    [
                        html.P("Motor Trend Car Road Tests from 1974 featuring 32 automobiles with performance and design specifications including fuel efficiency (mpg), engine displacement, horsepower, weight, and transmission type. Classic dataset for regression analysis.", className="text-muted"),
                        html.H6("Dimensions"),
                        html.P(f"{mtcars.shape[0]} rows × {mtcars.shape[1]} columns"),
                        html.H6("Numeric Variables"),
                        html.Code(", ".join(mtcars.select_dtypes(include=[np.number]).columns.tolist())),
                        html.H6("Categorical Variables", className="mt-2"),
                        html.Code(", ".join(mtcars.select_dtypes(exclude=[np.number]).columns.tolist())),
                        html.Hr(),
                        dbc.Table.from_dataframe(mtcars.head(8), striped=True, bordered=False, hover=True),
                    ],
                    title="🚗 mtcars",
                ),
            ],
            start_collapsed=True,
            flush=True,
        ),
    ],
    fluid=True,
    className="py-4",
)


# -----------------------------
# DISCRETE TABS
# -----------------------------
tips_num, tips_cat = col_types(tips)
peng_num, peng_cat = col_types(penguins)
diam_num, diam_cat = col_types(diamonds)

# Bar Chart controls
bar_controls = [
    dbc.Label("Dataset"),
    dcc.Dropdown(
        id="bar-ds",
        options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())],
        value="Tips",
        clearable=False,
    ),
    dbc.Label("X (category)", className="mt-2"),
    dcc.Dropdown(id="bar-x", clearable=False),
    dbc.Label("Color (optional)", className="mt-2"),
    dcc.Dropdown(id="bar-color", clearable=True),
    dbc.Label("Orientation", className="mt-2"),
    dbc.RadioItems(
        id="bar-orient",
        options=[
            {"label": "Vertical", "value": "v"},
            {"label": "Horizontal", "value": "h"},
        ],
        value="v",
        inline=True,
    ),
]

bar_layout = create_chart_layout(
    "bar",
    "Bar Chart",
    "A classic categorical comparison plot. Great for counts or aggregated values.",
    [
        "Use Color to split categories.",
        "Horizontal orientation helps when labels are long.",
        "In Plotly Express, bars aggregate by default if you pass y.",
    ],
    bar_controls,
)

# Stacked bar controls
stack_controls = [
    dbc.Label("Dataset"),
    dcc.Dropdown(
        id="stack-ds",
        options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())],
        value="Tips",
        clearable=False,
    ),
    dbc.Label("X (category)", className="mt-2"),
    dcc.Dropdown(id="stack-x", clearable=False),
    dbc.Label("Color (stack by)", className="mt-2"),
    dcc.Dropdown(id="stack-color", clearable=False),
    dbc.Label("Barmode", className="mt-2"),
    dcc.Dropdown(
        id="stack-barmode",
        options=[{"label": m, "value": m} for m in ["stack", "group", "overlay"]],
        value="stack",
        clearable=False,
    ),
]

stack_layout = create_chart_layout(
    "stack",
    "Stacked/Grouped Bar",
    "Compare category totals and how they break down by a second categorical variable.",
    [
        "stack emphasizes part-to-whole per category.",
        "group emphasizes side-by-side comparison of subgroups.",
        "overlay can be useful but can hide information.",
    ],
    stack_controls,
)

# Lollipop controls (go.Scatter + segments)
lolli_controls = [
    dbc.Label("Dataset"),
    dcc.Dropdown(
        id="lolli-ds",
        options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())],
        value="Tips",
        clearable=False,
    ),
    dbc.Label("Category", className="mt-2"),
    dcc.Dropdown(id="lolli-cat", clearable=False),
    dbc.Label("Value (numeric)", className="mt-2"),
    dcc.Dropdown(id="lolli-val", clearable=False),
    dbc.Label("Top N", className="mt-2"),
    dcc.Slider(
        id="lolli-topn",
        min=5,
        max=30,
        step=1,
        value=10,
        marks={5: "5", 30: "30", 10: "10"},
        tooltip={"placement": "bottom"},
    ),
    dbc.Label("Color (optional)", className="mt-2"),
    dcc.Dropdown(id="lolli-color", clearable=True),
]

lolli_layout = create_chart_layout(
    "lolli",
    "Lollipop Chart",
    "A bar-chart alternative: a line segment from zero + a dot at the value.",
    [
        "Great for ranked comparisons.",
        "Use Top N to focus attention.",
        "Works best with a single numeric summary per category.",
    ],
    lolli_controls,
)

# Treemap controls
tree_controls = [
    dbc.Label("Dataset"),
    dcc.Dropdown(
        id="tree-ds",
        options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())],
        value="Diamonds",
        clearable=False,
    ),
    dbc.Label("Path (hierarchy)", className="mt-2"),
    dcc.Dropdown(id="tree-path", multi=True),
    dbc.Label("Value (optional numeric)", className="mt-2"),
    dcc.Dropdown(id="tree-val", clearable=True),
]

tree_layout = create_chart_layout(
    "tree",
    "Treemap",
    "Hierarchical part-to-whole visualization using nested rectangles.",
    [
        "Add multiple path levels to create hierarchy.",
        "Use value to size boxes (otherwise counts).",
        "Works best with a small number of categories per level.",
    ],
    tree_controls,
)

# Sunburst controls
sun_controls = [
    dbc.Label("Dataset"),
    dcc.Dropdown(
        id="sun-ds",
        options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())],
        value="Diamonds",
        clearable=False,
    ),
    dbc.Label("Path (hierarchy)", className="mt-2"),
    dcc.Dropdown(id="sun-path", multi=True),
    dbc.Label("Value (optional numeric)", className="mt-2"),
    dcc.Dropdown(id="sun-val", clearable=True),
]

sun_layout = create_chart_layout(
    "sun",
    "Sunburst",
    "A radial hierarchical chart. Good for drill-down exploration.",
    [
        "Like treemap, but circular.",
        "Use path levels to define the rings.",
        "Works best when hierarchy is meaningful and not too deep.",
    ],
    sun_controls,
)

# Waffle controls
waffle_controls = [
    dbc.Label("Dataset"),
    dcc.Dropdown(
        id="waffle-ds",
        options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())],
        value="Tips",
        clearable=False,
    ),
    dbc.Label("Variable (categorical)", className="mt-2"),
    dcc.Dropdown(id="waffle-var", clearable=False),
    dbc.Label("Rows", className="mt-2"),
    dcc.Slider(
        id="waffle-rows",
        min=5,
        max=25,
        step=1,
        value=10,
        marks={5: "5", 25: "25", 10: "10"},
        tooltip={"placement": "bottom"},
    ),
]

waffle_layout = create_chart_layout(
    "waffle",
    "Waffle Chart",
    "A waffle chart approximates proportions using a grid of tiles. Plotly has no native waffle trace, so we simulate it.",
    [
        "Increase Rows for finer resolution.",
        "Works best for a small number of categories.",
        "This implementation allocates tiles proportionally to category frequency.",
    ],
    waffle_controls,
)

categorical_tabs = dbc.Tabs(
    id="categorical-tabs",
    active_tab="d-bar",
    children=[
        dbc.Tab(label="Bar Chart", tab_id="d-bar", children=bar_layout),
        dbc.Tab(label="Stacked Bar", tab_id="d-stack", children=stack_layout),
        dbc.Tab(label="Lollipop", tab_id="d-lolli", children=lolli_layout),
        dbc.Tab(label="Treemap", tab_id="d-tree", children=tree_layout),
        dbc.Tab(label="Sunburst", tab_id="d-sun", children=sun_layout),
        dbc.Tab(label="Waffle", tab_id="d-waffle", children=waffle_layout),
    ],
)

categorical_layout = dbc.Container([html.H2("Categorical Data Visualizations", className="mb-3"), categorical_tabs], fluid=True, className="py-4")

# ECDF controls and layout for discrete data
cont1_controls_ecdf = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="ecdf-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Iris", clearable=False),
    # Use all available datasets for ECDF
    
    dbc.Label("Variable (numeric)", className="mt-2"),
    dcc.Dropdown(id="ecdf-var", clearable=False),
    dbc.Label("Color (optional category)", className="mt-2"),
    dcc.Dropdown(id="ecdf-color", clearable=True),
]
ecdf_layout = create_chart_layout(
    "ecdf",
    "ECDF (px.ecdf)",
    "The empirical cumulative distribution function shows the fraction of data ≤ x.",
    ["Great for comparing distributions without binning.", "Steeper sections mean higher density."],
    cont1_controls_ecdf,
)

# Dot Plot controls and layout for discrete data
dot_controls = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="dot-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Tips", clearable=False),
    dbc.Label("Variable (numeric)", className="mt-2"),
    dcc.Dropdown(id="dot-var", clearable=False),
    dbc.Label("Color (optional category)", className="mt-2"),
    dcc.Dropdown(id="dot-color", clearable=True),
]
dot_layout = create_chart_layout(
    "dot",
    "Dot Plot",
    "Shows individual data points for discrete numeric values, useful for small to medium datasets.",
    ["Great for visualizing exact values and their frequency.", "Works best with discrete or countable data.", "Stacked dots show multiple occurrences."],
    dot_controls,
)

# Strip Plot controls and layout for discrete data
strip_controls = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="strip-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Tips", clearable=False),
    dbc.Label("Variable (numeric)", className="mt-2"),
    dcc.Dropdown(id="strip-var", clearable=False),
    dbc.Label("Category (optional)", className="mt-2"),
    dcc.Dropdown(id="strip-cat", clearable=True),
]
strip_layout = create_chart_layout(
    "strip",
    "Strip Plot (px.strip)",
    "Displays all data points along a single axis with jittering to prevent overlap.",
    ["Shows distribution and individual values simultaneously.", "Jittering reveals overlapping points.", "Useful for comparing groups."],
    strip_controls,
)

# Count Plot controls and layout for discrete data
count_controls = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="count-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Tips", clearable=False),
    dbc.Label("Variable (discrete numeric)", className="mt-2"),
    dcc.Dropdown(id="count-var", clearable=False),
    dbc.Label("Grouping (optional category)", className="mt-2"),
    dcc.Dropdown(id="count-group", clearable=True),
]
count_layout = create_chart_layout(
    "count",
    "Count Plot (px.bar)",
    "Bar chart showing frequency of discrete numeric values.",
    ["Perfect for counting occurrences of discrete values.", "Shows distribution of countable data.", "Use grouping to compare across categories."],
    count_controls,
)

# Discrete Data tabs and layout
discrete_tabs = dbc.Tabs(
    id="discrete-tabs",
    active_tab="disc-ecdf",
    children=[
        dbc.Tab(label="ECDF", tab_id="disc-ecdf", children=ecdf_layout),
        dbc.Tab(label="Dot Plot", tab_id="disc-dot", children=dot_layout),
        dbc.Tab(label="Strip Plot", tab_id="disc-strip", children=strip_layout),
        dbc.Tab(label="Count Plot", tab_id="disc-count", children=count_layout),
    ],
)
discrete_layout = dbc.Container([html.H2("Discrete Data Visualizations", className="mb-3"), discrete_tabs], fluid=True, className="py-4")


# -----------------------------
# CONTINUOUS (1 VAR) TABS
# -----------------------------
cont1_controls_hist = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="hist-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Diamonds", clearable=False),
    dbc.Label("Variable (numeric)", className="mt-2"),
    dcc.Dropdown(id="hist-var", clearable=False),
    dbc.Label("Color (optional category)", className="mt-2"),
    dcc.Dropdown(id="hist-color", clearable=True),
    dbc.Label("Bins", className="mt-2"),
    dcc.Slider(
        id="hist-bins",
        min=5,
        max=80,
        step=1,
        value=30,
        marks={5: "5", 80: "80", 30: "30"},
        tooltip={"placement": "bottom"},
    ),
]
hist_layout = create_chart_layout(
    "hist",
    "Histogram",
    "Shows the distribution of a single numeric variable by binning values.",
    ["Use more bins for detail; fewer for stability.", "Look for skew, multimodality, and outliers."],
    cont1_controls_hist,
)

cont1_controls_violin = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="viol-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Tips", clearable=False),
    dbc.Label("Variable (numeric)", className="mt-2"),
    dcc.Dropdown(id="viol-var", clearable=False),
    dbc.Label("Color (optional category)", className="mt-2"),
    dcc.Dropdown(id="viol-color", clearable=True),
    dbc.Label("Show points (Raincloud style)", className="mt-2"),
    dbc.Switch(id="viol-points", value=True, label="points='all'"),
]
viol_layout = create_chart_layout(
    "viol",
    "Density / Violin + Raincloud",
    "A violin plot shows a smoothed density; adding points creates a raincloud-style view.",
    ["Use points to show raw data.", "Violin shape reflects density; watch for long tails."],
    cont1_controls_violin,
)

cont1_controls_box = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="box-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Penguins", clearable=False),
    dbc.Label("Y (numeric)", className="mt-2"),
    dcc.Dropdown(id="box-y", clearable=False),
    dbc.Label("X (category)", className="mt-2"),
    dcc.Dropdown(id="box-x", clearable=False),
    dbc.Label("Color (optional)", className="mt-2"),
    dcc.Dropdown(id="box-color", clearable=True),
]
box_layout = create_chart_layout(
    "box",
    "Box Plot",
    "Summarizes distributions across groups: median, IQR, whiskers, and outliers.",
    ["Use for quick group comparisons.", "Outliers can be informative—don’t hide them too quickly."],
    cont1_controls_box,
)

cont1_controls_ridge = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="ridge-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Penguins", clearable=False),
    dbc.Label("Variable (numeric)", className="mt-2"),
    dcc.Dropdown(id="ridge-var", clearable=False),
    dbc.Label("Group (category)", className="mt-2"),
    dcc.Dropdown(id="ridge-group", clearable=False),
    dbc.Label("Color (optional category)", className="mt-2"),
    dcc.Dropdown(id="ridge-color", clearable=True),
]
ridge_layout = create_chart_layout(
    "ridge",
    "Ridgeline",
    "Ridgeline charts stack densities by group. Here we approximate using multiple horizontal violins.",
    ["Best when you have a few groups.", "Helps compare distribution shapes across categories."],
    cont1_controls_ridge,
)

cont1_tabs = dbc.Tabs(
    id="cont1-tabs",
    active_tab="c1-hist",
    children=[
        dbc.Tab(label="Histogram", tab_id="c1-hist", children=hist_layout),
        dbc.Tab(label="Density / Violin", tab_id="c1-violin", children=viol_layout),
        dbc.Tab(label="Box Plot", tab_id="c1-box", children=box_layout),
        dbc.Tab(label="Ridgeline", tab_id="c1-ridge", children=ridge_layout),
    ],
)
cont1_layout = dbc.Container([html.H2("Continuous Distributions (1 Variable)", className="mb-3"), cont1_tabs], fluid=True, className="py-4")


# -----------------------------
# CONTINUOUS (2+ VARS) TABS
# -----------------------------
cont2_controls_scatter = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="scat-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Penguins", clearable=False),
    dbc.Label("X", className="mt-2"),
    dcc.Dropdown(id="scat-x", clearable=False),
    dbc.Label("Y", className="mt-2"),
    dcc.Dropdown(id="scat-y", clearable=False),
    dbc.Label("Color (optional)", className="mt-2"),
    dcc.Dropdown(id="scat-color", clearable=True),
    dbc.Label("Size (optional numeric)", className="mt-2"),
    dcc.Dropdown(id="scat-size", clearable=True),
]
scat_layout = create_chart_layout(
    "scat",
    "Scatter",
    "Explore relationships, clusters, and outliers between two numeric variables.",
    ["Add color to reveal subgroup structure.", "Add size for a third numeric dimension (sparingly)."],
    cont2_controls_scatter,
)

cont2_controls_line = [
    dbc.Label("Gapminder Countries"),
    dcc.Dropdown(
        id="line-countries",
        options=[{"label": c, "value": c} for c in sorted(gapminder["country"].unique())],
        value=["United States", "China", "India"],
        multi=True,
    ),
    dbc.Label("Y variable", className="mt-2"),
    dcc.Dropdown(
        id="line-y",
        options=[{"label": v, "value": v} for v in ["lifeExp", "gdpPercap", "pop"]],
        value="lifeExp",
        clearable=False,
    ),
]
line_layout = create_chart_layout(
    "line",
    "Line Chart — Gapminder",
    "Track change over time for one or more countries.",
    ["Use multiple countries for comparison.", "Choose y=pop for scale effects (consider log axis if needed)."],
    cont2_controls_line,
)

cont2_controls_trend = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="trend-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Tips", clearable=False),
    dbc.Label("X (numeric)", className="mt-2"),
    dcc.Dropdown(id="trend-x", clearable=False),
    dbc.Label("Y (numeric)", className="mt-2"),
    dcc.Dropdown(id="trend-y", clearable=False),
    dbc.Label("Color (optional category)", className="mt-2"),
    dcc.Dropdown(id="trend-color", clearable=True),
]
trend_layout = create_chart_layout(
    "trend",
    "Trendline",
    "Add an OLS regression trendline to a scatter plot to summarize the relationship.",
    ["Trendlines show a model summary, not causation.", "Watch for nonlinearity and heteroscedasticity."],
    cont2_controls_trend,
)

cont2_controls_bubble = [
    dbc.Label("Year (Gapminder)", className="mt-2"),
    dcc.Dropdown(
        id="bubble-year",
        options=[{"label": int(y), "value": int(y)} for y in sorted(gapminder["year"].unique())],
        value=2007,
        clearable=False,
    ),
    dbc.Label("X", className="mt-2"),
    dcc.Dropdown(
        id="bubble-x",
        options=[{"label": v, "value": v} for v in ["gdpPercap", "lifeExp"]],
        value="gdpPercap",
        clearable=False,
    ),
    dbc.Label("Y", className="mt-2"),
    dcc.Dropdown(
        id="bubble-y",
        options=[{"label": v, "value": v} for v in ["lifeExp", "gdpPercap"]],
        value="lifeExp",
        clearable=False,
    ),
]
bubble_layout = create_chart_layout(
    "bubble",
    "Bubble Chart — Gapminder",
    "A scatter plot where marker size encodes population and color encodes continent.",
    ["Use log scale on GDP per capita if appropriate.", "Be cautious with size comparisons (human perception is nonlinear)."],
    cont2_controls_bubble,
)

cont2_controls_anim = [
    dbc.Label("X", className="mt-2"),
    dcc.Dropdown(
        id="anim-x",
        options=[{"label": v, "value": v} for v in ["gdpPercap", "lifeExp"]],
        value="gdpPercap",
        clearable=False,
    ),
    dbc.Label("Y", className="mt-2"),
    dcc.Dropdown(
        id="anim-y",
        options=[{"label": v, "value": v} for v in ["lifeExp", "gdpPercap"]],
        value="lifeExp",
        clearable=False,
    ),
]
anim_layout = create_chart_layout(
    "anim",
    "Animated Scatter — Gapminder",
    "Animate a scatter plot through time (year) to show change dynamics.",
    ["Great for storytelling.", "Keep axes consistent to avoid misleading movement."],
    cont2_controls_anim,
)

cont2_controls_parallel = [
    dbc.Label("Iris Dimensions (numeric)", className="mt-2"),
    dcc.Dropdown(
        id="par-dims",
        options=[{"label": c, "value": c} for c in iris.select_dtypes(include=[np.number]).columns],
        value=iris.select_dtypes(include=[np.number]).columns.tolist(),
        multi=True,
    ),
]
par_layout = create_chart_layout(
    "par",
    "Parallel Coordinates — Iris",
    "Visualize multivariate numeric data by drawing each row as a polyline across axes.",
    ["Use color to separate classes (here: species).", "Try fewer dimensions for readability."],
    cont2_controls_parallel,
)

cont2_controls_3d = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="s3d-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Penguins", clearable=False),
    dbc.Label("X", className="mt-2"),
    dcc.Dropdown(id="s3d-x", clearable=False),
    dbc.Label("Y", className="mt-2"),
    dcc.Dropdown(id="s3d-y", clearable=False),
    dbc.Label("Z", className="mt-2"),
    dcc.Dropdown(id="s3d-z", clearable=False),
    dbc.Label("Color (optional)", className="mt-2"),
    dcc.Dropdown(id="s3d-color", clearable=True),
]
s3d_layout = create_chart_layout(
    "s3d",
    "3D Scatter",
    "Add a third axis for numeric data. Useful for exploration—harder for precise comparison.",
    ["Rotate to inspect clusters.", "Prefer 2D for communication unless 3D adds real value."],
    cont2_controls_3d,
)

# Heatmap controls and layout (moved here for cont2_tabs)
mixed_controls_heat = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="heat-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Penguins", clearable=False),
    dbc.Label("Color scale", className="mt-2"),
    dcc.Dropdown(
        id="heat-scale",
        options=[{"label": s, "value": s} for s in ["Viridis", "Cividis", "Plasma", "Blues", "RdBu"]],
        value="Viridis",
        clearable=False,
    ),
]
heat_layout = create_chart_layout(
    "heat",
    "Heatmap (Correlation Matrix)",
    "A compact view of correlations among numeric variables.",
    ["Look for blocks of high correlation (multicollinearity).", "Correlation ≠ causation."],
    mixed_controls_heat,
)

cont2_tabs = dbc.Tabs(
    id="cont2-tabs",
    active_tab="c2-scat",
    children=[
        dbc.Tab(label="Scatter", tab_id="c2-scat", children=scat_layout),
        dbc.Tab(label="Line", tab_id="c2-line", children=line_layout),
        dbc.Tab(label="Trendline", tab_id="c2-trend", children=trend_layout),
        dbc.Tab(label="Bubble", tab_id="c2-bubble", children=bubble_layout),
        dbc.Tab(label="Animated", tab_id="c2-anim", children=anim_layout),
        dbc.Tab(label="Parallel", tab_id="c2-par", children=par_layout),
        dbc.Tab(label="3D Scatter", tab_id="c2-3d", children=s3d_layout),
        dbc.Tab(label="Heatmap", tab_id="c2-heat", children=heat_layout),
    ],
)
cont2_layout = dbc.Container([html.H2("Continuous Relationships (2+ Variables)", className="mb-3"), cont2_tabs], fluid=True, className="py-4")


# -----------------------------
# MIXED / CATEGORICAL TABS
# -----------------------------
mixed_controls_facet = [
    dbc.Label("Dataset"),
    dcc.Dropdown(id="facet-ds", options=[{"label": k, "value": k} for k in sorted(DATASETS.keys())], value="Tips", clearable=False),
    dbc.Label("X (category)", className="mt-2"),
    dcc.Dropdown(id="facet-x", clearable=False),
    dbc.Label("Color (optional)", className="mt-2"),
    dcc.Dropdown(id="facet-color", clearable=True),
    dbc.Label("Facet Column (optional)", className="mt-2"),
    dcc.Dropdown(id="facet-col", clearable=True),
    dbc.Label("Facet Row (optional)", className="mt-2"),
    dcc.Dropdown(id="facet-row", clearable=True),
]
facet_layout = create_chart_layout(
    "facet",
    "Facet Grid",
    "Small multiples: the same plot repeated across subgroups to compare patterns.",
    ["Keep facets to a manageable number.", "Use facets when scales and structure are comparable."],
    mixed_controls_facet,
)

mixed_controls_sankey = [
    dbc.Label("Node padding"),
    dcc.Slider(
        id="sankey-pad",
        min=2,
        max=40,
        step=1,
        value=15,
        marks={2: "2", 40: "40", 15: "15"},
        tooltip={"placement": "bottom"},
    ),
]
sankey_layout = create_chart_layout(
    "sankey",
    "Sankey — Hardcoded Example",
    "Sankey diagrams visualize flow between stages. This example uses fixed flows to teach the trace structure.",
    ["Increase node padding for readability.", "Sankey is best when flows matter more than precise values."],
    mixed_controls_sankey,
)

mixed_controls_barrace = [
    dbc.Label("Y variable (Gapminder)", className="mt-2"),
    dcc.Dropdown(
        id="race-y",
        options=[{"label": v, "value": v} for v in ["gdpPercap", "lifeExp", "pop"]],
        value="pop",
        clearable=False,
    ),
    dbc.Label("Top N", className="mt-2"),
    dcc.Slider(
        id="race-topn",
        min=5,
        max=25,
        step=1,
        value=10,
        marks={5: "5", 25: "25", 10: "10"},
        tooltip={"placement": "bottom"},
    ),
]
race_layout = create_chart_layout(
    "race",
    "Bar Race — Gapminder",
    "Animated ranking over time. Here we show top-N countries per year.",
    ["Use Top N to keep the animation readable.", "Animations are storytelling tools—pair with narration/annotation."],
    mixed_controls_barrace,
)

mixed_tabs = dbc.Tabs(
    id="mixed-tabs",
    active_tab="m-facet",
    children=[
        dbc.Tab(label="Facet Grid", tab_id="m-facet", children=facet_layout),
        dbc.Tab(label="Sankey", tab_id="m-sankey", children=sankey_layout),
        dbc.Tab(label="Bar Race", tab_id="m-race", children=race_layout),
    ],
)
mixed_layout = dbc.Container([html.H2("Mixed / Categorical Visualizations", className="mb-3"), mixed_tabs], fluid=True, className="py-4")


# -----------------------------
# Main Layout Wrapper (dark mode styling)
# -----------------------------
app.layout = html.Div(
    id="page-wrapper",
    children=[
        navbar,
        dbc.Container([main_tabs, html.Div(id="main-content")], fluid=True, className="py-3"),
    ],
    style={"minHeight": "100vh"},
)


# -----------------------------
# Callbacks: Navigation + Theming
# -----------------------------
@callback(
    Output("main-tabs", "active_tab"),
    Input("btn-go-categorical", "n_clicks"),
    Input("btn-go-discrete", "n_clicks"),
    Input("btn-go-continuous", "n_clicks"),
    Input("btn-go-mixed", "n_clicks"),
    prevent_initial_call=True,
)
def jump_tabs(n1, n_disc, n2, n3):
    ctx = dash.callback_context
    if not ctx.triggered:
        return no_update
    trig = ctx.triggered[0]["prop_id"].split(".")[0]
    if trig == "btn-go-categorical":
        return "tab-categorical"
    if trig == "btn-go-discrete":
        return "tab-discrete"
    if trig == "btn-go-continuous":
        return "tab-cont2"
    if trig == "btn-go-mixed":
        return "tab-mixed"
    return no_update


@callback(
    Output("main-content", "children"),
    Input("main-tabs", "active_tab"),
)
def render_main(active):
    if active == "tab-welcome":
        return welcome_layout
    if active == "tab-datasets":
        return datasets_layout
    if active == "tab-categorical":
        return categorical_layout
    if active == "tab-discrete":
        return discrete_layout
    if active == "tab-cont1":
        return cont1_layout
    if active == "tab-cont2":
        return cont2_layout
    if active == "tab-mixed":
        return mixed_layout
    return welcome_layout


@callback(
    Output("page-wrapper", "style"),
    Input("dark-mode", "value"),
)
def set_page_style(dark):
    if dark:
        return {"minHeight": "100vh", "backgroundColor": "#111111", "color": "white"}
    return {"minHeight": "100vh", "backgroundColor": "white", "color": "black"}


def tmpl(dark: bool):
    return "plotly_dark" if dark else "plotly_white"


def get_ds(name):
    return DATASETS[name].copy()


# -----------------------------
# Dynamic dropdown population (small, but improves UX)
# -----------------------------
def dataset_columns_for_discrete(ds_name):
    df = get_ds(ds_name)
    num, cat = col_types(df)
    if not cat:
        cat = df.columns.tolist()
    return df, num, cat


@callback(
    Output("bar-x", "options"),
    Output("bar-x", "value"),
    Output("bar-color", "options"),
    Input("bar-ds", "value"),
)
def bar_populate(ds):
    df, num, cat = dataset_columns_for_discrete(ds)
    x = cat[0] if cat else df.columns[0]
    return ([{"label": c, "value": c} for c in cat], x, [{"label": c, "value": c} for c in cat])


@callback(
    Output("stack-x", "options"),
    Output("stack-x", "value"),
    Output("stack-color", "options"),
    Output("stack-color", "value"),
    Input("stack-ds", "value"),
)
def stack_populate(ds):
    df, num, cat = dataset_columns_for_discrete(ds)
    x = cat[0] if cat else df.columns[0]
    color = cat[1] if len(cat) > 1 else x
    return ([{"label": c, "value": c} for c in cat], x, [{"label": c, "value": c} for c in cat], color)


@callback(
    Output("lolli-cat", "options"),
    Output("lolli-cat", "value"),
    Output("lolli-val", "options"),
    Output("lolli-val", "value"),
    Output("lolli-color", "options"),
    Output("lolli-topn", "max"),
    Input("lolli-ds", "value"),
)
def lolli_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    catv = cat[0] if cat else df.columns[0]
    val = num[0] if num else df.columns[0]
    
    # Get max categories for Top N slider
    max_cats = df[catv].nunique() if catv in df.columns else 30
    max_n = min(max_cats, 50)  # Cap at 50 for performance
    marks = {i: str(i) for i in range(5, max_n + 1, 5)} if max_n >= 10 else {i: str(i) for i in range(5, max_n + 1)}
    
    return (
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
        catv,
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        val,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
        max_n,
    )


@callback(
    Output("tree-path", "options"),
    Output("tree-path", "value"),
    Output("tree-val", "options"),
    Input("tree-ds", "value"),
)
def tree_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    default_path = cat[:2] if len(cat) >= 2 else cat[:1]
    return (
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
        default_path,
        [{"label": c, "value": c} for c in num],
    )


@callback(
    Output("sun-path", "options"),
    Output("sun-path", "value"),
    Output("sun-val", "options"),
    Input("sun-ds", "value"),
)
def sun_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    default_path = cat[:2] if len(cat) >= 2 else cat[:1]
    return (
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
        default_path,
        [{"label": c, "value": c} for c in num],
    )


@callback(
    Output("waffle-var", "options"),
    Output("waffle-var", "value"),
    Input("waffle-ds", "value"),
)
def waffle_populate(ds):
    df = get_ds(ds)
    _, cat = col_types(df)
    v = cat[0] if cat else df.columns[0]
    return ([{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns], v)


@callback(
    Output("hist-var", "options"),
    Output("hist-var", "value"),
    Output("hist-color", "options"),
    Input("hist-ds", "value"),
)
def hist_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    v = num[0] if num else df.columns[0]
    return (
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        v,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
    )


@callback(
    Output("hist-bins", "marks"),
    Input("hist-bins", "value"),
)
def hist_bins_marks(current):
    # Show only min, max, and the current selection
    min_v, max_v = 5, 80
    current = int(current) if current is not None else 30
    return {min_v: str(min_v), max_v: str(max_v), current: str(current)}


@callback(
    Output("lolli-topn", "marks"),
    Input("lolli-topn", "value"),
    State("lolli-topn", "min"),
    State("lolli-topn", "max"),
)
def lolli_marks(current, min_v, max_v):
    current = int(current) if current is not None else min_v
    return {min_v: str(min_v), max_v: str(max_v), current: str(current)}


@callback(
    Output("waffle-rows", "marks"),
    Input("waffle-rows", "value"),
    State("waffle-rows", "min"),
    State("waffle-rows", "max"),
)
def waffle_rows_marks(current, min_v, max_v):
    current = int(current) if current is not None else min_v
    return {min_v: str(min_v), max_v: str(max_v), current: str(current)}


@callback(
    Output("sankey-pad", "marks"),
    Input("sankey-pad", "value"),
    State("sankey-pad", "min"),
    State("sankey-pad", "max"),
)
def sankey_pad_marks(current, min_v, max_v):
    current = int(current) if current is not None else min_v
    return {min_v: str(min_v), max_v: str(max_v), current: str(current)}


@callback(
    Output("race-topn", "marks"),
    Input("race-topn", "value"),
    State("race-topn", "min"),
    State("race-topn", "max"),
)
def race_topn_marks(current, min_v, max_v):
    current = int(current) if current is not None else min_v
    return {min_v: str(min_v), max_v: str(max_v), current: str(current)}


@callback(
    Output("viol-var", "options"),
    Output("viol-var", "value"),
    Output("viol-color", "options"),
    Input("viol-ds", "value"),
)
def viol_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    v = num[0] if num else df.columns[0]
    return (
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        v,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
    )


@callback(
    Output("box-y", "options"),
    Output("box-y", "value"),
    Output("box-x", "options"),
    Output("box-x", "value"),
    Output("box-color", "options"),
    Input("box-ds", "value"),
)
def box_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    y = num[0] if num else df.columns[0]
    x = cat[0] if cat else df.columns[0]
    return (
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        y,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
        x,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
    )


@callback(
    Output("ridge-var", "options"),
    Output("ridge-var", "value"),
    Output("ridge-group", "options"),
    Output("ridge-group", "value"),
    Output("ridge-color", "options"),
    Input("ridge-ds", "value"),
)
def ridge_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    v = num[0] if num else df.columns[0]
    g = cat[0] if cat else df.columns[0]
    return (
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        v,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
        g,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
    )


@callback(
    Output("ecdf-var", "options"),
    Output("ecdf-var", "value"),
    Output("ecdf-color", "options"),
    Input("ecdf-ds", "value"),
)
def ecdf_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    v = num[0] if num else df.columns[0]
    return (
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        v,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
    )


@callback(
    Output("dot-var", "options"),
    Output("dot-var", "value"),
    Output("dot-color", "options"),
    Input("dot-ds", "value"),
)
def dot_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    v = num[0] if num else df.columns[0]
    return (
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        v,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
    )


@callback(
    Output("strip-var", "options"),
    Output("strip-var", "value"),
    Output("strip-cat", "options"),
    Input("strip-ds", "value"),
)
def strip_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    v = num[0] if num else df.columns[0]
    return (
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        v,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
    )


@callback(
    Output("count-var", "options"),
    Output("count-var", "value"),
    Output("count-group", "options"),
    Input("count-ds", "value"),
)
def count_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    v = num[0] if num else df.columns[0]
    return (
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        v,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
    )


@callback(
    Output("scat-x", "options"),
    Output("scat-x", "value"),
    Output("scat-y", "options"),
    Output("scat-y", "value"),
    Output("scat-color", "options"),
    Output("scat-size", "options"),
    Input("scat-ds", "value"),
)
def scat_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    x = num[0] if len(num) > 0 else df.columns[0]
    y = num[1] if len(num) > 1 else x
    return (
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        x,
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        y,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
    )


@callback(
    Output("trend-x", "options"),
    Output("trend-x", "value"),
    Output("trend-y", "options"),
    Output("trend-y", "value"),
    Output("trend-color", "options"),
    Input("trend-ds", "value"),
)
def trend_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    xv = num[0] if len(num) > 0 else df.columns[0]
    yv = num[1] if len(num) > 1 else xv
    num_opts = [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns]
    cat_opts = [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns]
    return num_opts, xv, num_opts, yv, cat_opts


@callback(
    Output("s3d-x", "options"),
    Output("s3d-x", "value"),
    Output("s3d-y", "options"),
    Output("s3d-y", "value"),
    Output("s3d-z", "options"),
    Output("s3d-z", "value"),
    Output("s3d-color", "options"),
    Input("s3d-ds", "value"),
)
def s3d_populate(ds):
    df = get_ds(ds)
    num, cat = col_types(df)
    x = num[0] if len(num) > 0 else df.columns[0]
    y = num[1] if len(num) > 1 else x
    z = num[2] if len(num) > 2 else y
    return (
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        x,
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        y,
        [{"label": c, "value": c} for c in num] or [{"label": c, "value": c} for c in df.columns],
        z,
        [{"label": c, "value": c} for c in cat] or [{"label": c, "value": c} for c in df.columns],
    )


@callback(
    Output("facet-x", "options"),
    Output("facet-x", "value"),
    Output("facet-color", "options"),
    Output("facet-col", "options"),
    Output("facet-row", "options"),
    Input("facet-ds", "value"),
)
def facet_populate(ds):
    df = get_ds(ds)
    _, cat = col_types(df)
    if not cat:
        cat = df.columns.tolist()
    x = cat[0]
    opts = [{"label": c, "value": c} for c in cat]
    return opts, x, opts, opts, opts


# -----------------------------
# Plot + Code Callbacks (one per tab)
# -----------------------------
@callback(
    Output("bar-plot", "figure"),
    Output("bar-code", "children"),
    Input("bar-ds", "value"),
    Input("bar-x", "value"),
    Input("bar-color", "value"),
    Input("bar-orient", "value"),
    Input("dark-mode", "value"),
)
def render_bar(ds, x, color, orient, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [x, color] if color else [x])
    if orient == "h":
        fig = px.bar(df, y=x, color=color, orientation="h", title=f"{ds}: Bar by {x}")
        code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={["{x}"] + ([f"{color!s}"] if "{color}" != "None" and "{color}" != "" else [])})
fig = px.bar(df, y="{x}", color={repr(color)}, orientation="h", title="{ds}: Bar by {x}")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    else:
        fig = px.bar(df, x=x, color=color, title=f"{ds}: Bar by {x}")
        code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={["{x}"] + ([f"{color!s}"] if "{color}" != "None" and "{color}" != "" else [])})
fig = px.bar(df, x="{x}", color={repr(color)}, title="{ds}: Bar by {x}")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    fig.update_layout(template=tmpl(dark))
    return fig, code


@callback(
    Output("stack-plot", "figure"),
    Output("stack-code", "children"),
    Input("stack-ds", "value"),
    Input("stack-x", "value"),
    Input("stack-color", "value"),
    Input("stack-barmode", "value"),
    Input("dark-mode", "value"),
)
def render_stack(ds, x, color, barmode, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [x, color])
    fig = px.bar(df, x=x, color=color, barmode=barmode, title=f"{ds}: {barmode} bar — x={x}, color={color}")
    fig.update_layout(template=tmpl(dark))
    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset=["{x}", "{color}"])
fig = px.bar(df, x="{x}", color="{color}", barmode="{barmode}",
             title="{ds}: {barmode} bar — x={x}, color={color}")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("lolli-plot", "figure"),
    Output("lolli-code", "children"),
    Input("lolli-ds", "value"),
    Input("lolli-cat", "value"),
    Input("lolli-val", "value"),
    Input("lolli-topn", "value"),
    Input("lolli-color", "value"),
    Input("dark-mode", "value"),
)
def render_lollipop(ds, cat, val, topn, color, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [cat, val] + ([color] if color else []))

    # Aggregate: mean(val) per category (and optional color)
    group_cols = [cat] + ([color] if color else [])
    agg = df.groupby(group_cols, dropna=False)[val].mean().reset_index()
    # Build ranking by the primary category only (sum over color levels)
    rank = agg.groupby(cat)[val].sum().sort_values(ascending=False).head(int(topn)).index.tolist()
    agg = agg[agg[cat].isin(rank)].copy()
    agg["__rank__"] = pd.Categorical(agg[cat], categories=rank[::-1], ordered=True)
    agg = agg.sort_values("__rank__")

    fig = go.Figure()

    if color:
        for lvl, sub in agg.groupby(color):
            # Add stems (lines from 0 to value)
            for idx, row in sub.iterrows():
                fig.add_trace(
                    go.Scatter(
                        x=[0, row[val]],
                        y=[row["__rank__"], row["__rank__"]],
                        mode="lines",
                        line=dict(width=2),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            # Add points
            fig.add_trace(
                go.Scatter(
                    x=sub[val],
                    y=sub["__rank__"],
                    mode="markers",
                    name=str(lvl),
                    marker=dict(size=12),
                    hovertemplate=f"{cat}=%{{y}}<br>{val}=%{{x:.3g}}<extra>{color}={lvl}</extra>",
                )
            )
    else:
        # Add stems (lines from 0 to value)
        for idx, row in agg.iterrows():
            fig.add_trace(
                go.Scatter(
                    x=[0, row[val]],
                    y=[row["__rank__"], row["__rank__"]],
                    mode="lines",
                    line=dict(width=2, color="gray"),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        # Add points
        fig.add_trace(
            go.Scatter(
                x=agg[val],
                y=agg["__rank__"],
                mode="markers",
                marker=dict(size=12, color="steelblue"),
                hovertemplate=f"{cat}=%{{y}}<br>{val}=%{{x:.3g}}<extra></extra>",
                showlegend=False,
            )
        )

    fig.update_layout(
        title=f"{ds}: Lollipop (mean {val}) by {cat}" + (f" colored by {color}" if color else ""),
        xaxis_title=val,
        yaxis_title=cat,
        template=tmpl(dark),
        height=600,
    )

    code = f"""```python
import pandas as pd
import plotly.graph_objects as go

df = DATASETS["{ds}"].dropna(subset={["{cat}", "{val}"] + ([f"{color!s}"] if "{color}" not in ["None", ""] else [])})
group_cols = ["{cat}"]{f' + ["{color}"]' if color else ""}
agg = df.groupby(group_cols)[ "{val}" ].mean().reset_index()

# rank categories by total value, then keep top N
topn = {int(topn)}
rank = agg.groupby("{cat}")["{val}"].sum().sort_values(ascending=False).head(topn).index.tolist()
agg = agg[agg["{cat}"].isin(rank)].copy()

fig = go.Figure()
# Add line segments + points (lollipop)
# (see app code for the full construction)
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("tree-plot", "figure"),
    Output("tree-code", "children"),
    Input("tree-ds", "value"),
    Input("tree-path", "value"),
    Input("tree-val", "value"),
    Input("dark-mode", "value"),
)
def render_treemap(ds, path, val, dark):
    df = get_ds(ds)
    path = path or []
    use_cols = list(path) + ([val] if val else [])
    df = safe_dropna(df, use_cols)

    if path:
        fig = px.treemap(df, path=path, values=val, title=f"{ds}: Treemap")
    else:
        fig = px.treemap(df, path=[df.columns[0]], values=val, title=f"{ds}: Treemap")
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={use_cols})
fig = px.treemap(df, path={path if path else [df.columns[0]]}, values={repr(val)}, title="{ds}: Treemap")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("sun-plot", "figure"),
    Output("sun-code", "children"),
    Input("sun-ds", "value"),
    Input("sun-path", "value"),
    Input("sun-val", "value"),
    Input("dark-mode", "value"),
)
def render_sunburst(ds, path, val, dark):
    df = get_ds(ds)
    path = path or []
    use_cols = list(path) + ([val] if val else [])
    df = safe_dropna(df, use_cols)

    if path:
        fig = px.sunburst(df, path=path, values=val, title=f"{ds}: Sunburst")
    else:
        fig = px.sunburst(df, path=[df.columns[0]], values=val, title=f"{ds}: Sunburst")
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={use_cols})
fig = px.sunburst(df, path={path if path else [df.columns[0]]}, values={repr(val)}, title="{ds}: Sunburst")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("waffle-plot", "figure"),
    Output("waffle-code", "children"),
    Input("waffle-ds", "value"),
    Input("waffle-var", "value"),
    Input("waffle-rows", "value"),
    Input("dark-mode", "value"),
)
def render_waffle(ds, var, rows, dark):
    if not var:
        return no_update, no_update

    df = get_ds(ds)
    df = safe_dropna(df, [var])

    rows = int(rows)
    cols = rows  # square grid
    total_squares = rows * cols
    
    counts = df[var].value_counts()
    total = counts.sum()
    
    grid_data = []
    current_pos = 0
    for cat, count in counts.items():
        squares = int((count / total) * total_squares)
        for _ in range(squares):
            grid_data.append({
                'x': current_pos % cols,
                'y': current_pos // cols,
                'category': str(cat)
            })
            current_pos += 1
    
    # Fill remaining squares if any due to rounding
    while current_pos < total_squares:
        grid_data.append({
            'x': current_pos % cols,
            'y': current_pos // cols,
            'category': 'Other'
        })
        current_pos += 1
    
    df_grid = pd.DataFrame(grid_data)
    
    fig = px.scatter(
        df_grid, 
        x='x', 
        y='y', 
        color='category',
        title=f"{ds}: Waffle Chart of {var} (grid {rows}×{rows})"
    )
    fig.update_traces(marker=dict(size=20, symbol='square'))
    fig.update_layout(
        template=tmpl(dark),
        xaxis=dict(showgrid=False, showticklabels=False, visible=False),
        yaxis=dict(showgrid=False, showticklabels=False, visible=False),
        height=600,
        legend_title_text=var
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)

    code = f"""```python
import pandas as pd
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset=["{var}"])
counts = df["{var}"].value_counts()
total = counts.sum()
rows = {rows}
cols = {cols}

# Create grid data
grid_data = []
current_pos = 0
for cat, count in counts.items():
    squares = int((count / total) * rows * cols)
    for _ in range(squares):
        grid_data.append({{'x': current_pos % cols, 'y': current_pos // cols, 'category': str(cat)}})
        current_pos += 1

df_grid = pd.DataFrame(grid_data)
fig = px.scatter(df_grid, x='x', y='y', color='category')
fig.update_traces(marker=dict(size=20, symbol='square'))
fig.update_layout(template="{tmpl(dark)}", xaxis=dict(visible=False), yaxis=dict(visible=False))
fig.show()
```"""
    return fig, code


@callback(
    Output("hist-plot", "figure"),
    Output("hist-code", "children"),
    Input("hist-ds", "value"),
    Input("hist-var", "value"),
    Input("hist-bins", "value"),
    Input("dark-mode", "value"),
)
def render_hist(ds, var, bins, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [var])
    bins = int(bins)

    fig = px.histogram(df, x=var, nbins=bins, title=f"{ds}: Histogram of {var}")
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset=["{var}"])
fig = px.histogram(df, x="{var}", nbins={bins}, title="{ds}: Histogram of {var}")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("viol-plot", "figure"),
    Output("viol-code", "children"),
    Input("viol-ds", "value"),
    Input("viol-var", "value"),
    Input("viol-points", "value"),
    Input("dark-mode", "value"),
)
def render_violin(ds, var, show_points, dark):
    df = get_ds(ds)
    if var is None:
        num, _ = col_types(df)
        var = num[0] if num else df.columns[0]

    df = safe_dropna(df, [var])

    fig = go.Figure(
        go.Violin(
            y=df[var],
            name=var,
            box_visible=True,
            meanline_visible=True,
            points="all" if show_points else False,
            side="positive" if show_points else "both",
            jitter=0.25 if show_points else 0,
        )
    )
    fig.update_layout(title=f"{ds}: Violin of {var}", template=tmpl(dark), height=600)

    code = f"""```python
import plotly.graph_objects as go

df = DATASETS["{ds}"].dropna(subset=["{var}"])
fig = go.Figure(go.Violin(
    y=df["{var}"],
    box_visible=True,
    meanline_visible=True,
    points={'"all"' if show_points else "False"},
    side={'"positive"' if show_points else '"both"'},
    jitter={0.25 if show_points else 0}
))
fig.update_layout(template="{tmpl(dark)}", title="{ds}: Violin of {var}")
fig.show()
```"""
    return fig, code


@callback(
    Output("box-plot", "figure"),
    Output("box-code", "children"),
    Input("box-ds", "value"),
    Input("box-y", "value"),
    Input("box-x", "value"),
    Input("dark-mode", "value"),
)
def render_box(ds, y, x, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [x, y])

    fig = px.box(df, x=x, y=y, points="outliers", title=f"{ds}: Box of {y} by {x}")
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset=["{x}", "{y}"])
fig = px.box(df, x="{x}", y="{y}", points="outliers", title="{ds}: Box of {y} by {x}")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("ridge-plot", "figure"),
    Output("ridge-code", "children"),
    Input("ridge-ds", "value"),
    Input("ridge-var", "value"),
    Input("ridge-group", "value"),
    Input("dark-mode", "value"),
)
def render_ridge(ds, var, group, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [var, group])

    groups = [g for g in df[group].dropna().unique().tolist()][:8]  # keep it readable
    fig = go.Figure()
    for g in groups:
        sub = df[df[group] == g]
        fig.add_trace(
            go.Violin(
                x=sub[var],
                name=str(g),
                orientation="h",
                side="positive",
                width=2,
                points=False,
                meanline_visible=False,
                showlegend=False,
            )
        )
    fig.update_layout(
        title=f"{ds}: Ridgeline-ish violins of {var} by {group} (first {len(groups)} groups)",
        template=tmpl(dark),
        height=650,
        xaxis_title=var,
        yaxis_title=group,
    )

    code = f"""```python
import plotly.graph_objects as go

df = DATASETS["{ds}"].dropna(subset=["{var}", "{group}"])
groups = df["{group}"].dropna().unique()[:8]

fig = go.Figure()
for g in groups:
    sub = df[df["{group}"] == g]
    fig.add_trace(go.Violin(
        x=sub["{var}"], name=str(g),
        orientation="h", side="positive", points=False, showlegend=False
    ))
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("ecdf-plot", "figure"),
    Output("ecdf-code", "children"),
    Input("ecdf-ds", "value"),
    Input("ecdf-var", "value"),
    Input("ecdf-color", "value"),
    Input("dark-mode", "value"),
)
def render_ecdf(ds, var, color, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [var] + ([color] if color else []))

    fig = px.ecdf(df, x=var, color=color, title=f"{ds}: ECDF of {var}")
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={["{var}"] + ([f"{color!s}"] if "{color}" not in ["None", ""] else [])})
fig = px.ecdf(df, x="{var}", color={repr(color)}, title="{ds}: ECDF of {var}")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("dot-plot", "figure"),
    Output("dot-code", "children"),
    Input("dot-ds", "value"),
    Input("dot-var", "value"),
    Input("dot-color", "value"),
    Input("dark-mode", "value"),
)
def render_dot(ds, var, color, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [var] + ([color] if color else []))

    # Create a count of each value
    value_counts = df.groupby([var] + ([color] if color else [])).size().reset_index(name='count')
    
    # Create y-coordinates for stacking
    value_counts['y'] = value_counts.groupby(var).cumcount() + 1
    
    fig = px.scatter(
        value_counts, 
        x=var, 
        y='y',
        color=color if color else None,
        title=f"{ds}: Dot Plot of {var}",
        labels={'y': 'Count'}
    )
    fig.update_traces(marker=dict(size=10))
    fig.update_yaxes(title='Frequency')
    fig.update_layout(template=tmpl(dark), showlegend=True if color else False)

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={[f"{var}"] + ([f"{color!s}"] if "{color}" not in ["None", ""] else [])})
value_counts = df.groupby(['{var}'] + {[f'{color}'] if color else []}).size().reset_index(name='count')
value_counts['y'] = value_counts.groupby('{var}').cumcount() + 1
fig = px.scatter(value_counts, x="{var}", y='y', color={repr(color)}, title="{ds}: Dot Plot of {var}", labels={{'y': 'Count'}})
fig.update_traces(marker=dict(size=10))
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("strip-plot", "figure"),
    Output("strip-code", "children"),
    Input("strip-ds", "value"),
    Input("strip-var", "value"),
    Input("strip-cat", "value"),
    Input("dark-mode", "value"),
)
def render_strip(ds, var, cat, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [var] + ([cat] if cat else []))

    fig = px.strip(
        df, 
        y=cat if cat else None,
        x=var,
        color=cat if cat else None,
        title=f"{ds}: Strip Plot of {var}"
    )
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={[f"{var}"] + ([f"{cat!s}"] if "{cat}" not in ["None", ""] else [])})
fig = px.strip(df, y={repr(cat)}, x="{var}", color={repr(cat)}, title="{ds}: Strip Plot of {var}")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("count-plot", "figure"),
    Output("count-code", "children"),
    Input("count-ds", "value"),
    Input("count-var", "value"),
    Input("count-group", "value"),
    Input("dark-mode", "value"),
)
def render_count(ds, var, group, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [var] + ([group] if group else []))

    # Count occurrences
    if group:
        count_df = df.groupby([var, group]).size().reset_index(name='count')
        fig = px.bar(
            count_df,
            x=var,
            y='count',
            color=group,
            title=f"{ds}: Count of {var} by {group}",
            barmode='group'
        )
    else:
        count_df = df[var].value_counts().reset_index()
        count_df.columns = [var, 'count']
        fig = px.bar(
            count_df,
            x=var,
            y='count',
            title=f"{ds}: Count of {var}"
        )
    
    fig.update_layout(template=tmpl(dark), yaxis_title='Frequency')

    code_group = f'count_df = df.groupby(["{var}", "{group}"]).size().reset_index(name="count")' if group else f'count_df = df["{var}"].value_counts().reset_index()\ncount_df.columns = ["{var}", "count"]'
    color_arg = f', color="{group}", barmode="group"' if group else ''
    
    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={[f"{var}"] + ([f"{group!s}"] if "{group}" not in ["None", ""] else [])})
{code_group}
fig = px.bar(count_df, x="{var}", y='count'{color_arg}, title="{ds}: Count of {var}")
fig.update_layout(template="{tmpl(dark)}", yaxis_title='Frequency')
fig.show()
```"""
    return fig, code


@callback(
    Output("scat-plot", "figure"),
    Output("scat-code", "children"),
    Input("scat-ds", "value"),
    Input("scat-x", "value"),
    Input("scat-y", "value"),
    Input("scat-color", "value"),
    Input("scat-size", "value"),
    Input("dark-mode", "value"),
)
def render_scatter(ds, x, y, color, size, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [x, y] + ([color] if color else []) + ([size] if size else []))

    fig = px.scatter(df, x=x, y=y, color=color, size=size, title=f"{ds}: Scatter {y} vs {x}")
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={["{x}", "{y}"] + ([f"{color!s}"] if "{color}" not in ["None", ""] else []) + ([f"{size!s}"] if "{size}" not in ["None", ""] else [])})
fig = px.scatter(df, x="{x}", y="{y}", color={repr(color)}, size={repr(size)}, title="{ds}: Scatter {y} vs {x}")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("line-plot", "figure"),
    Output("line-code", "children"),
    Input("line-countries", "value"),
    Input("line-y", "value"),
    Input("dark-mode", "value"),
)
def render_line(countries, y, dark):
    df = gapminder[gapminder["country"].isin(countries)].copy()
    fig = px.line(df, x="year", y=y, color="country", title=f"Gapminder: {y} over time")
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = gapminder[gapminder["country"].isin({countries})]
fig = px.line(df, x="year", y="{y}", color="country", title="Gapminder: {y} over time")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("trend-plot", "figure"),
    Output("trend-code", "children"),
    Input("trend-ds", "value"),
    Input("trend-x", "value"),
    Input("trend-y", "value"),
    Input("dark-mode", "value"),
)
def render_trend(ds, x, y, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [x, y])

    fig = px.scatter(df, x=x, y=y, trendline="ols", title=f"{ds}: Trendline (OLS) — {y} vs {x}")
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset=["{x}", "{y}"])
fig = px.scatter(df, x="{x}", y="{y}", trendline="ols", title="{ds}: Trendline (OLS) — {y} vs {x}")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("bubble-plot", "figure"),
    Output("bubble-code", "children"),
    Input("bubble-year", "value"),
    Input("bubble-x", "value"),
    Input("bubble-y", "value"),
    Input("dark-mode", "value"),
)
def render_bubble(year, x, y, dark):
    df = gapminder[gapminder["year"] == int(year)].copy()
    fig = px.scatter(
        df,
        x=x,
        y=y,
        size="pop",
        color="continent",
        hover_name="country",
        size_max=60,
        title=f"Gapminder {year}: Bubble chart",
    )
    fig.update_layout(template=tmpl(dark))
    if x == "gdpPercap":
        fig.update_xaxes(type="log")

    code = f"""```python
import plotly.express as px

df = gapminder[gapminder["year"] == {int(year)}]
fig = px.scatter(df, x="{x}", y="{y}", size="pop", color="continent",
                 hover_name="country", size_max=60, title="Gapminder {int(year)}: Bubble chart")
fig.update_layout(template="{tmpl(dark)}")
{'fig.update_xaxes(type="log")' if x == "gdpPercap" else ""}
fig.show()
```"""
    return fig, code


@callback(
    Output("anim-plot", "figure"),
    Output("anim-code", "children"),
    Input("anim-x", "value"),
    Input("anim-y", "value"),
    Input("dark-mode", "value"),
)
def render_animated(anim_x, anim_y, dark):
    df = gapminder.copy()
    fig = px.scatter(
        df,
        x=anim_x,
        y=anim_y,
        animation_frame="year",
        animation_group="country",
        size="pop",
        color="continent",
        hover_name="country",
        size_max=50,
        log_x=True if anim_x == "gdpPercap" else False,
        title="Gapminder: Animated scatter",
    )
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

fig = px.scatter(
    gapminder, x="{anim_x}", y="{anim_y}",
    animation_frame="year", animation_group="country",
    size="pop", color="continent", hover_name="country",
    size_max=50, log_x={True if anim_x == "gdpPercap" else False},
    title="Gapminder: Animated scatter"
)
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("par-plot", "figure"),
    Output("par-code", "children"),
    Input("par-dims", "value"),
    Input("dark-mode", "value"),
)
def render_parallel(dims, dark):
    dims = dims or iris.select_dtypes(include=[np.number]).columns.tolist()
    fig = px.parallel_coordinates(
        iris,
        dimensions=dims,
        color="species_id" if "species_id" in iris.columns else None,
        title="Iris: Parallel coordinates",
    )
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

dims = {dims}
fig = px.parallel_coordinates(iris, dimensions=dims, color="species_id")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("s3d-plot", "figure"),
    Output("s3d-code", "children"),
    Input("s3d-ds", "value"),
    Input("s3d-x", "value"),
    Input("s3d-y", "value"),
    Input("s3d-z", "value"),
    Input("s3d-color", "value"),
    Input("dark-mode", "value"),
)
def render_3d(ds, x, y, z, color, dark):
    df = get_ds(ds)
    df = safe_dropna(df, [x, y, z] + ([color] if color else []))

    fig = px.scatter_3d(df, x=x, y=y, z=z, color=color, title=f"{ds}: 3D scatter")
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={["{x}", "{y}", "{z}"] + ([f"{color!s}"] if "{color}" not in ["None", ""] else [])})
fig = px.scatter_3d(df, x="{x}", y="{y}", z="{z}", color={repr(color)}, title="{ds}: 3D scatter")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("facet-plot", "figure"),
    Output("facet-code", "children"),
    Input("facet-ds", "value"),
    Input("facet-x", "value"),
    Input("facet-color", "value"),
    Input("facet-col", "value"),
    Input("facet-row", "value"),
    Input("dark-mode", "value"),
)
def render_facet(ds, x, color, facet_col, facet_row, dark):
    df = get_ds(ds)
    use_cols = [c for c in [x, color, facet_col, facet_row] if c]
    df = safe_dropna(df, use_cols)

    fig = px.bar(
        df,
        x=x,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        title=f"{ds}: Faceted bar — x={x}",
    )
    fig.update_layout(template=tmpl(dark))

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].dropna(subset={use_cols})
fig = px.bar(df, x="{x}", color={repr(color)}, facet_col={repr(facet_col)}, facet_row={repr(facet_row)},
             title="{ds}: Faceted bar — x={x}")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("heat-plot", "figure"),
    Output("heat-code", "children"),
    Input("heat-ds", "value"),
    Input("heat-scale", "value"),
    Input("dark-mode", "value"),
)
def render_heatmap(ds, scale, dark):
    df = get_ds(ds)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df[num_cols].dropna()

    corr = df.corr(numeric_only=True)
    fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale=scale, title=f"{ds}: Correlation heatmap")
    fig.update_layout(template=tmpl(dark), height=650)

    code = f"""```python
import plotly.express as px

df = DATASETS["{ds}"].select_dtypes(include=["number"]).dropna()
corr = df.corr()
fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="{scale}",
                title="{ds}: Correlation heatmap")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


@callback(
    Output("sankey-plot", "figure"),
    Output("sankey-code", "children"),
    Input("sankey-pad", "value"),
    Input("dark-mode", "value"),
)
def render_sankey(pad, dark):
    pad = int(pad)
    labels = ["Acquire", "Browse", "Signup", "Purchase", "Churn", "Support"]
    source = [0, 1, 2, 1, 3, 2]
    target = [1, 2, 3, 4, 5, 5]
    value = [120, 90, 50, 40, 20, 15]

    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(
                    pad=pad,
                    thickness=18,
                    line=dict(width=0.5),
                    label=labels,
                ),
                link=dict(source=source, target=target, value=value),
            )
        ]
    )
    fig.update_layout(title="Sankey: Example Flow", template=tmpl(dark), height=600)

    code = f"""```python
import plotly.graph_objects as go

labels = {labels}
source = {source}
target = {target}
value = {value}

fig = go.Figure(go.Sankey(
    node=dict(pad={pad}, thickness=18, label=labels),
    link=dict(source=source, target=target, value=value)
))
fig.update_layout(template="{tmpl(dark)}", title="Sankey: Example Flow")
fig.show()
```"""
    return fig, code


@callback(
    Output("race-plot", "figure"),
    Output("race-code", "children"),
    Input("race-y", "value"),
    Input("race-topn", "value"),
    Input("dark-mode", "value"),
)
def render_race(y, topn, dark):
    topn = int(topn)
    df = gapminder.copy()

    # Build top-N per year
    pieces = []
    for yr, sub in df.groupby("year"):
        sub2 = sub.sort_values(y, ascending=False).head(topn).copy()
        pieces.append(sub2)
    df_top = pd.concat(pieces, ignore_index=True)

    fig = px.bar(
        df_top,
        x=y,
        y="country",
        color="continent",
        orientation="h",
        animation_frame="year",
        range_x=[0, df_top[y].max() * 1.05],
        title=f"Gapminder: Top {topn} by {y} (animated)",
    )
    fig.update_layout(template=tmpl(dark), height=700)
    fig.update_yaxes(categoryorder="total ascending")

    code = f"""```python
import pandas as pd
import plotly.express as px

topn = {topn}
y = "{y}"

pieces = []
for yr, sub in gapminder.groupby("year"):
    pieces.append(sub.sort_values(y, ascending=False).head(topn))
df_top = pd.concat(pieces, ignore_index=True)

fig = px.bar(df_top, x=y, y="country", color="continent", orientation="h",
             animation_frame="year",
             range_x=[0, df_top[y].max() * 1.05],
             title=f"Gapminder: Top {{topn}} by {{y}} (animated)")
fig.update_layout(template="{tmpl(dark)}")
fig.show()
```"""
    return fig, code


# -----------------------------
# Entrypoint
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True, port=8061)
