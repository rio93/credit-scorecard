from __future__ import annotations

import json
import math
import io
import base64
from pathlib import Path
from urllib.parse import quote

import dash
import dash_bootstrap_components as dbc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dash import Input, Output, State, callback_context, dash_table, dcc, html, no_update
from sklearn.metrics import roc_curve

from app.scoring import (
    SplitFrames,
    add_interactions,
    auto_bin,
    bin_summary,
    bin_series,
    calculate_scores,
    dataframe_from_json,
    dataframe_to_json,
    deserialize_edges,
    format_edge,
    fit_model,
    make_bin_chart,
    numeric_bin_label,
    parse_edges,
    parse_upload,
    normalize_target,
    scorecard_points,
    short_label,
    stratified_split,
    write_excel,
    write_report,
)


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY], suppress_callback_exceptions=True)
server = app.server


def section_title(text: str):
    return html.H2(text, className="section-title")


def step_title(number: int | str, title: str, help_text: str | None = None):
    return html.Div(
        [
            html.Div(
                [
                    html.Span(str(number), className="step-number"),
                    html.Div(
                        [
                            html.H2(title, className="section-title"),
                            html.Div(help_text, className="section-help") if help_text else None,
                        ],
                        className="step-title-copy",
                    ),
                ],
                className="step-title",
            )
        ]
    )


def control_group(title: str, children, help_text: str | None = None):
    return html.Div(
        [
            html.Div(
                [
                    html.Div(title, className="control-group-title"),
                    html.Div(help_text, className="control-group-help") if help_text else None,
                ],
                className="control-group-head",
            ),
            html.Div(children, className="control-group-body"),
        ],
        className="control-group",
    )


def slider_block(label: str, slider_id: str, value: int):
    return html.Div(
        [
            dbc.Label(label),
            dcc.Slider(id=slider_id, min=0, max=100, step=5, value=value, marks={0: "0", 50: "50", 100: "100"}, tooltip={"placement": "bottom", "always_visible": True}),
        ],
        className="slider-block",
    )


def result_table(table_id: str, title: str):
    return html.Div(
        [
            html.H3(title, className="table-title"),
            dash_table.DataTable(
                id=table_id,
                page_size=8,
                style_table={"overflowX": "auto"},
                style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "7px", "textAlign": "left"},
                style_header={"backgroundColor": "#1f2937", "color": "white", "fontWeight": "bold"},
            ),
        ],
        className="panel table-panel",
    )


def empty_chart(title: str):
    return html.Div(
        [
            html.Div(title, className="simple-chart-title"),
            html.Div("Load data and bin a variable.", className="muted"),
        ],
        className="simple-chart",
    )


def simple_bin_chart(summary: pd.DataFrame, title: str):
    if summary is None or summary.empty:
        return empty_chart(title)
    data = summary.copy()
    total_rows = max(float(data["total"].sum()), 1.0)
    max_total = max(float(data["total"].max()), 1.0)
    max_bad_rate = max(float(data["bad_rate"].max()), 0.01)
    rate_axis_max = min(1.0, max(0.1, max_bad_rate * 1.25))
    total_iv = float(data["iv"].sum())
    plot_height = 260
    bar_area_height = 220
    bar_width = 86
    gap = 10
    plot_width = max(360, len(data) * (bar_width + gap))
    points = []
    bars = []
    labels = []
    for idx, (_, row) in enumerate(data.iterrows()):
        total = float(row["total"])
        goods = float(row["goods"])
        bads = float(row["bads"])
        height = max(22, int(bar_area_height * total / max_total))
        goods_pct = 100 * goods / total if total else 0
        bads_pct = 100 * bads / total if total else 0
        share = total / total_rows
        x = idx * (bar_width + gap) + (bar_width / 2)
        y = plot_height - (float(row["bad_rate"]) / rate_axis_max * bar_area_height)
        points.append((x, y, row["bad_rate"]))
        bars.append(
            html.Div(
                [
                    html.Div(f"{int(total):,}", className="bin-count"),
                    html.Div(
                        [
                            html.Div(style={"height": f"{bads_pct:.2f}%"}, className="bar-bads"),
                            html.Div(style={"height": f"{goods_pct:.2f}%"}, className="bar-goods"),
                        ],
                        className="stacked-bar",
                        style={"height": f"{height}px"},
                        title=f"{row['bin']} | total {int(total):,} | bad rate {row['bad_rate']:.2%} | IV {row['iv']:.4f}",
                    ),
                ],
                className="bin-column",
                style={"width": f"{bar_width}px"},
            )
        )
        labels.append(
            html.Div(
                [
                    html.Div(str(row["bin"]), className="bin-label", title=str(row["bin"])),
                    html.Div(
                        [
                            html.Span(f"{share:.1%} rows"),
                        ],
                        className="bin-stats",
                    ),
                ],
                className="bin-label-cell",
                style={"width": f"{bar_width}px"},
            )
        )
    rate_markers = [
        html.Div(
            [
                html.Div(className="rate-dot"),
                html.Div(f"{rate:.1%}", className="rate-label"),
            ],
            className="rate-marker",
            style={"left": f"{x}px", "top": f"{y}px"},
        )
        for x, y, rate in points
    ]
    line_segments = []
    for (x1, y1, _), (x2, y2, _) in zip(points[:-1], points[1:]):
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(dy, dx))
        line_segments.append(
            html.Div(
                className="bad-rate-segment",
                style={
                    "left": f"{x1}px",
                    "top": f"{y1}px",
                    "width": f"{length}px",
                    "transform": f"rotate({angle}deg)",
                },
            )
        )
    count_ticks = [max_total, max_total / 2, 0]
    rate_ticks = [rate_axis_max, rate_axis_max / 2, 0]
    return html.Div(
        [
            html.Div(
                [
                    html.Div(title, className="simple-chart-title"),
                    html.Div(f"Total IV {total_iv:.4f}", className="iv-pill"),
                ],
                className="simple-chart-head",
            ),
            html.Div(
                [
                    html.Span([html.I(className="legend-dot goods-dot"), "Goods"]),
                    html.Span([html.I(className="legend-dot bads-dot"), "Bads"]),
                    html.Span([html.I(className="legend-line"), "Bad Rate"]),
                ],
                className="simple-legend",
            ),
            html.Div(
                [
                    html.Div(
                        [html.Span(f"{tick:,.0f}") for tick in count_ticks],
                        className="count-axis",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(bars, className="simple-bars", style={"width": f"{plot_width}px", "height": f"{plot_height}px"}),
                                    html.Div(line_segments, className="rate-line-layer"),
                                    html.Div(rate_markers, className="rate-marker-layer"),
                                ],
                                className="plot-layer",
                                style={"width": f"{plot_width}px", "height": f"{plot_height}px"},
                            ),
                            html.Div(labels, className="bin-label-row", style={"width": f"{plot_width}px"}),
                        ],
                        className="plot-scroll",
                    ),
                    html.Div(
                        [html.Span(f"{tick:.0%}") for tick in rate_ticks],
                        className="rate-axis",
                    ),
                ],
                className="axis-chart",
            ),
        ],
        className="simple-chart",
    )


def data_setup_tab():
    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(1, "Data Upload", "Start with one dataset, or use prepared Train/Test files below."),
                            dcc.Upload(
                                id="upload-data",
                                children=html.Div(["Drop CSV, Excel, or Parquet here or ", html.A("browse")]),
                                className="upload-box",
                                multiple=False,
                            ),
                            html.Div(id="upload-status", className="status-line"),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Target"), dcc.Dropdown(id="target-dropdown")], md=4),
                                    dbc.Col([dbc.Label("Variables"), dcc.Dropdown(id="variable-dropdown", multi=True)], md=8),
                                ],
                                className="control-row",
                            ),
                        ],
                        md=12,
                        lg=5,
                        className="panel",
                    ),
                    dbc.Col(
                        [
                            step_title(2, "Sample Setup", "Create a stratified split or load prepared samples."),
                            dcc.Checklist(
                                id="include-validation",
                                options=[{"label": "Create a validation set", "value": "yes"}],
                                value=["yes"],
                                className="mb-2",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(slider_block("Train", "train-slider", 60), md=4),
                                    dbc.Col(slider_block("Test", "test-slider", 20), md=4),
                                    dbc.Col(slider_block("Validation", "validation-slider", 20), md=4, id="validation-slider-col"),
                                ]
                            ),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Random Seed"), dbc.Input(id="split-seed", type="number", value=42, min=0, step=1)], md=3),
                                    dbc.Col(dbc.Button("Create Stratified Split", id="split-button", color="primary", className="wide-button"), md=4),
                                ],
                                className="control-row",
                            ),
                            html.Div(id="split-status", className="status-line"),
                        ],
                        md=12,
                        lg=7,
                        className="panel",
                    ),
                ],
                className="g-3",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title("2B", "Upload Prepared Train / Test / Validation", "Use this instead of stratified split when your samples are already prepared."),
                            dbc.Row(
                                [
                                    dbc.Col(dcc.Upload(id="train-upload", children=html.Div(["Train file"]), className="upload-box mini-upload", multiple=False), md=4),
                                    dbc.Col(dcc.Upload(id="test-upload", children=html.Div(["Test file"]), className="upload-box mini-upload", multiple=False), md=4),
                                    dbc.Col(dcc.Upload(id="validation-upload", children=html.Div(["Validation file optional"]), className="upload-box mini-upload", multiple=False), md=4),
                                ],
                                className="g-2 mt-2",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Manual Target"), dcc.Dropdown(id="manual-target-dropdown")], md=4),
                                    dbc.Col([dbc.Label("Manual Variables"), dcc.Dropdown(id="manual-variable-dropdown", multi=True)], md=8),
                                ],
                                className="control-row",
                            ),
                            dbc.Button("Use Uploaded Train/Test/Validation", id="manual-split-button", color="primary", outline=True, className="mt-2"),
                            html.Div(id="manual-split-status", className="status-line"),
                        ],
                        md=12,
                        className="panel prepared-samples-panel",
                    )
                ],
                className="g-3",
            ),
            dbc.Row(
                [
                    dbc.Col(result_table("dataset-overview-table", "Dataset Counts"), md=4),
                    dbc.Col(result_table("variable-summary-table", "Variable Summary"), md=8),
                ],
                className="g-3",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(3, "Project Save / Load", "Save progress after meaningful binning or modeling milestones."),
                            html.Div("Save your current app state and load it later to continue binning, modeling, reporting, and monitoring.", className="muted"),
                            dbc.Button("Save Project", id="save-project-button", color="primary", outline=True, className="me-2 mt-3"),
                            dcc.Upload(id="load-project-upload", children=dbc.Button("Load Project", color="secondary", outline=True, className="mt-3"), multiple=False),
                            html.Div(id="project-status", className="status-line"),
                        ],
                        md=12,
                        className="panel",
                    )
                ],
                className="g-3",
            ),
        ],
        className="tab-body",
    )


def binning_tab():
    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(1, "Parent Variable Binning", "Choose a variable, auto-bin or apply manual edges, then confirm it for modeling."),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Active Variable"), dcc.Dropdown(id="active-variable")], md=3),
                                    dbc.Col([dbc.Label("Max Auto Bins (Search Cap)"), dbc.Input(id="max-bins", type="number", value=8, min=2, max=10)], md=2),
                                    dbc.Col(dcc.Checklist(id="base-exact-bins", options=[{"label": "Use exact bin count", "value": "yes"}], value=[], className="mt-4"), md=2),
                                    dbc.Col([dbc.Label("Manual Numeric Edges"), dbc.Textarea(id="manual-edges", placeholder="-inf, 500, 700, inf", rows=2)], md=3),
                                    dbc.Col(
                                        [
                                            dbc.Button("Auto-Bin", id="auto-bin-button", color="primary", className="bin-action"),
                                            dbc.Button("Apply Edges", id="manual-bin-button", color="secondary", className="bin-action"),
                                        ],
                                        md=2,
                                    ),
                                ],
                                className="control-row",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(dbc.Button("Confirm Variable for Modeling", id="confirm-base-button", color="success", outline=True), md="auto"),
                                    dbc.Col(html.Div(id="bin-status", className="status-line inline-status"), md=True),
                                ],
                                className="control-row",
                            ),
                        ],
                        md=8,
                        className="panel",
                    ),
                    dbc.Col(
                        [
                            step_title(2, "Model Variable Workspace", "Confirmed variables stay here until you remove or reset them."),
                            html.Div("Use the x on a variable to remove it from the confirmed workspace. Original binned variables are still available as nested parents.", className="muted"),
                            html.Div(id="confirmed-variable-list", className="small-table"),
                            dcc.Dropdown(id="binning-model-variable-dropdown", multi=True, className="mt-2"),
                            dbc.Button("Remove All Confirmed Variables", id="clear-confirmed-button", color="warning", outline=True, className="wide-button mt-2"),
                            dbc.Button("Reset Binning Workspace", id="reset-binning-button", color="danger", outline=True, className="wide-button mt-2"),
                            html.Div(id="binning-reset-status", className="status-line"),
                            html.H3("Export Binned Data", className="table-title mt-3"),
                            dbc.Row(
                                [
                                    dbc.Col(
                                        dcc.Dropdown(
                                            id="binning-export-format",
                                            value="xlsx",
                                            clearable=False,
                                            options=[
                                                {"label": "Excel (.xlsx)", "value": "xlsx"},
                                                {"label": "Parquet (.parquet)", "value": "parquet"},
                                                {"label": "CSV (.csv)", "value": "csv"},
                                            ],
                                        ),
                                        md=7,
                                    ),
                                    dbc.Col(dbc.Button("Export", id="binning-export-button", color="primary", className="wide-button"), md=5),
                                ],
                                className="control-row",
                            ),
                            dcc.Loading(
                                html.Div(
                                    [
                                        html.Div("Export in progress...", className="export-progress-label"),
                                        dbc.Progress(value=100, striped=True, animated=True, className="export-progress"),
                                        html.Div(id="binning-export-status", className="status-line"),
                                    ],
                                    className="export-status-wrap",
                                ),
                                type="default",
                            ),
                        ],
                        md=4,
                        className="panel",
                    ),
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(html.Div(id="train-bin-chart", children=empty_chart("Train")), md=6),
                    dbc.Col(html.Div(id="test-bin-chart", children=empty_chart("Test")), md=6),
                ],
                className="chart-row",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(3, "Base Bin Merge Management", "Merge or unmerge bins for the active base variable."),
                            html.Div("Merge or unmerge bins for the active base variable. Nested parent bins will use these final merged bins.", className="muted"),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Bins to Merge"), dcc.Dropdown(id="merge-base-bins", multi=True)], md=5),
                                    dbc.Col([dbc.Label("Optional Custom Name"), dbc.Input(id="merge-base-name", placeholder="Leave blank for auto merge name", autoComplete="off")], md=3),
                                    dbc.Col(dbc.Button("Apply Merge", id="merge-base-button", color="secondary", className="wide-button"), md=2),
                                    dbc.Col([dbc.Label("Group to Unmerge"), dcc.Dropdown(id="unmerge-base-group")], md=2),
                                ],
                                className="control-row",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(dbc.Button("Unmerge Group", id="unmerge-base-button", color="warning", className="wide-button"), md=2),
                                    dbc.Col(html.Div(id="merge-base-status", className="status-line inline-status"), md=True),
                                ],
                                className="control-row",
                            ),
                            html.Div(id="merge-base-map", className="small-table"),
                        ],
                        md=12,
                        className="panel",
                    )
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(4, "Nested Variable Builder", "Route each parent bin to the child variable that best explains risk, then confirm into one combined feature."),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Parent Source"), dcc.Dropdown(id="parent-variable")], lg=3),
                                    dbc.Col([dbc.Label("Parent Bin"), dcc.Dropdown(id="parent-bin")], lg=3),
                                    dbc.Col([dbc.Label("Child Source"), dcc.Dropdown(id="child-variable")], lg=3),
                                    dbc.Col(
                                        [
                                            dbc.Label("Feature Mode"),
                                            dcc.RadioItems(
                                                id="nested-feature-mode",
                                                options=[
                                                    {"label": "Add to existing", "value": "existing"},
                                                    {"label": "Create new", "value": "new"},
                                                ],
                                                value="existing",
                                                inline=True,
                                                className="compact-radio",
                                            ),
                                        ],
                                        lg=3,
                                    ),
                                ],
                                className="control-row",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Nested Feature Workspace"), dcc.Dropdown(id="nested-feature-workspace")], lg=4),
                                    dbc.Col([dbc.Label("Optional Name Override"), dbc.Input(id="nested-feature-name", placeholder="Advanced: leave blank for auto name", autoComplete="off")], lg=4),
                                    dbc.Col(html.Div(id="nested-workspace-summary", className="nested-workspace-summary"), lg=4),
                                ],
                                className="control-row",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Child Max Bins (Search Cap)"), dbc.Input(id="child-max-bins", type="number", value=8, min=2, max=10)], md=2),
                                    dbc.Col(dcc.Checklist(id="child-exact-bins", options=[{"label": "Use exact child bin count", "value": "yes"}], value=[], className="mt-4"), md=2),
                                    dbc.Col([dbc.Label("Child Manual Numeric Edges"), dbc.Textarea(id="child-manual-edges", placeholder="-inf, 500, 700, inf", rows=2)], md=4),
                                    dbc.Col(
                                        [
                                            dbc.Button("Auto-Bin Child", id="preview-interaction-button", color="primary", className="bin-action"),
                                            dbc.Button("Apply Child Edges", id="child-manual-bin-button", color="primary", outline=True, className="bin-action"),
                                        ],
                                        md=4,
                                    ),
                                ],
                                className="control-row",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(html.Div(id="nested-train-chart", children=empty_chart("Nested Train")), md=6),
                                    dbc.Col(html.Div(id="nested-test-chart", children=empty_chart("Nested Test")), md=6),
                                ],
                                className="chart-row inner-chart-row",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(result_table("nested-train-table", "Nested Train WoE / IV"), md=6),
                                    dbc.Col(result_table("nested-test-table", "Nested Test WoE / IV"), md=6),
                                ],
                                className="g-3",
                            ),
                            dbc.Button("Confirm Nested Feature for Modeling", id="confirm-interaction-button", color="success", outline=True, className="mt-2"),
                            html.Div(id="interaction-status", className="status-line"),
                            html.Div(id="interaction-list", className="small-table"),
                        ],
                        md=12,
                        className="panel",
                    ),
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(5, "Combined Nested Review", "Review the full nested feature across Train and Test before modeling."),
                            dbc.Row(
                                [
                                    dbc.Col(html.Div(id="combined-nested-train-chart", children=empty_chart("Combined Nested Train")), md=6),
                                    dbc.Col(html.Div(id="combined-nested-test-chart", children=empty_chart("Combined Nested Test")), md=6),
                                ],
                                className="chart-row inner-chart-row",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(result_table("combined-nested-train-table", "Combined Train Bin / IV"), md=6),
                                    dbc.Col(result_table("combined-nested-test-table", "Combined Test Bin / IV"), md=6),
                                ],
                                className="g-3",
                            ),
                        ],
                        md=12,
                        className="panel",
                    ),
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(6, "Nested Merge Management", "Merge or unmerge combined nested bins without rebuilding the nested feature."),
                            html.Div("Merge or unmerge combined nested bins without rebuilding the nested feature.", className="muted"),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Nested Variable"), dcc.Dropdown(id="merge-nested-variable")], md=3),
                                    dbc.Col([dbc.Label("Bins to Merge"), dcc.Dropdown(id="merge-nested-bins", multi=True)], md=4),
                                    dbc.Col([dbc.Label("Optional Custom Name"), dbc.Input(id="merge-nested-name", placeholder="Leave blank for auto merge name", autoComplete="off")], md=3),
                                    dbc.Col(dbc.Button("Apply Merge", id="merge-nested-button", color="secondary", className="wide-button"), md=2),
                                ],
                                className="control-row",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Merged Group to Unmerge"), dcc.Dropdown(id="unmerge-nested-group")], md=5),
                                    dbc.Col(dbc.Button("Unmerge Group", id="unmerge-nested-button", color="warning", className="wide-button"), md=2),
                                ],
                                className="control-row",
                            ),
                            html.Div(id="merge-nested-status", className="status-line"),
                            html.Div(id="merge-nested-map", className="small-table"),
                        ],
                        md=12,
                        className="panel",
                    )
                ]
            ),
        ],
        className="tab-body",
    )


def modeling_tab():
    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(1, "Modeling & Score Scaling", "Fit the logistic model, review signs and VIF, then convert coefficients into points."),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Variables Used in Model"), dcc.Dropdown(id="model-variable-dropdown", multi=True)], md=12),
                                ],
                                className="control-row",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Base Score"), dbc.Input(id="base-score", type="number", value=600)], md=3),
                                    dbc.Col([dbc.Label("Odds at Base Score"), dbc.Input(id="base-odds", type="number", value=50)], md=3),
                                    dbc.Col([dbc.Label("PDO"), dbc.Input(id="pdo", type="number", value=20)], md=2),
                                    dbc.Col([dbc.Label("Bin Points Offset"), dbc.Input(id="points-offset", type="number", value=0)], md=2),
                                    dbc.Col(dbc.Button("Fit Logistic Regression", id="fit-button", color="success", className="wide-button"), md=2),
                                ],
                                className="control-row",
                            ),
                            html.Div(id="model-status", className="status-line"),
                        ],
                        md=12,
                        className="panel",
                    )
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(result_table("coeff-table", "Coefficient Sign Check"), md=4),
                    dbc.Col(result_table("vif-table", "VIF Audit"), md=4),
                    dbc.Col(result_table("metrics-table", "Performance Metrics"), md=4),
                ],
                className="g-3",
            ),
            dbc.Row([dbc.Col(result_table("scorecard-table", "Points Scorecard"), md=12)]),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(2, "Score Binning", "Create score bands from Train and mirror them to Test and Validation."),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Number of Score Bins"), dbc.Input(id="score-bin-count", type="number", value=5, min=2, max=20)], md=3),
                                    dbc.Col([dbc.Label("Manual Score Breakpoints"), dbc.Textarea(id="score-bin-breaks", placeholder="520, 580, 640, 700", rows=2)], md=7),
                                    dbc.Col(dbc.Button("Apply Score Bins", id="score-bin-button", color="primary", className="wide-button"), md=2),
                                ],
                                className="control-row",
                            ),
                            html.Div(id="score-bin-status", className="status-line"),
                            dbc.Row(
                                [
                                    dbc.Col(html.Div(id="score-bin-train-chart", children=empty_chart("Train Score Bins")), md=4, id="score-bin-train-chart-col"),
                                    dbc.Col(html.Div(id="score-bin-test-chart", children=empty_chart("Test Score Bins")), md=4, id="score-bin-test-chart-col"),
                                    dbc.Col(html.Div(id="score-bin-validation-chart", children=empty_chart("Validation Score Bins")), md=4, id="score-bin-validation-chart-col"),
                                ],
                                className="chart-row inner-chart-row",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(result_table("score-bin-train-table", "Train Score Bin / IV"), md=4, id="score-bin-train-table-col"),
                                    dbc.Col(result_table("score-bin-test-table", "Test Score Bin / IV"), md=4, id="score-bin-test-table-col"),
                                    dbc.Col(result_table("score-bin-validation-table", "Validation Score Bin / IV"), md=4, id="score-bin-validation-table-col"),
                                ],
                                className="g-3",
                            ),
                            step_title(3, "Score Groups", "Map score ranges into business-friendly risk groups."),
                            dbc.Row(
                                [
                                    dbc.Col([dbc.Label("Deep/Subprime Cutoff"), dbc.Input(id="score-cutoff-1", type="number", value=580)], md=3),
                                    dbc.Col([dbc.Label("Sub/Near Cutoff"), dbc.Input(id="score-cutoff-2", type="number", value=640)], md=3),
                                    dbc.Col([dbc.Label("Near/Prime Cutoff"), dbc.Input(id="score-cutoff-3", type="number", value=700)], md=3),
                                    dbc.Col([dbc.Label("Prime/Super Cutoff"), dbc.Input(id="score-cutoff-4", type="number", value=760)], md=3),
                                ],
                                className="control-row",
                            ),
                            html.Div(id="score-band-status", className="status-line"),
                        ],
                        md=12,
                        className="panel",
                    )
                ]
            ),
            dbc.Row([dbc.Col(result_table("score-band-table", "Score Group Summary"), md=12)]),
        ],
        className="tab-body",
    )


def variable_review_tab():
    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(1, "Final Variable Review", "Check every selected variable, its lineage, and its Train/Test binning before modeling."),
                            html.Div("Review every confirmed model variable graphically before fitting logistic regression.", className="muted"),
                            html.Div(id="variable-review-status", className="status-line"),
                        ],
                        md=12,
                        className="panel",
                    )
                ]
            ),
            html.Div(id="variable-review-page", className="report-page"),
        ],
        className="tab-body",
    )


def reporting_tab():
    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(1, "Report", "Consolidate model outputs, charts, exports, and scored datasets."),
                            html.Div("This page consolidates the fitted scorecard, selected variables, performance, score distributions, and score group summary.", className="muted"),
                            dbc.Button("Export Report to Excel", id="excel-button", color="primary", className="me-2 mt-3"),
                            dbc.Button("Generate HTML/PDF Report", id="report-button", color="secondary", className="mt-3"),
                            html.H3("Export Scored Dataset", className="table-title mt-4"),
                            dbc.Row(
                                [
                                    dbc.Col(
                                        dcc.Dropdown(
                                            id="scored-export-format",
                                            value="xlsx",
                                            clearable=False,
                                            options=[
                                                {"label": "Excel (.xlsx)", "value": "xlsx"},
                                                {"label": "CSV (.csv)", "value": "csv"},
                                                {"label": "Parquet (.parquet)", "value": "parquet"},
                                            ],
                                        ),
                                        md=3,
                                    ),
                                    dbc.Col(dbc.Button("Export Scored Dataset", id="scored-export-button", color="primary", outline=True, className="wide-button"), md=3),
                                ],
                                className="control-row",
                            ),
                            html.Div(id="export-status", className="status-line"),
                        ],
                        md=12,
                        className="panel",
                    )
                ]
            ),
            html.Div(id="report-page", className="report-page"),
        ],
        className="tab-body",
    )


def psi_csi_tab():
    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        [
                            step_title(1, "PSI / CSI Monitoring", "Compare development samples and uploaded monitoring files against Train."),
                            html.Div("Compare Train against Test, Validation if available, and optional uploaded monitoring datasets.", className="muted"),
                            dcc.Upload(
                                id="psi-csi-upload",
                                children=html.Div(["Drop CSV, Excel, or Parquet monitoring datasets here or ", html.A("browse")]),
                                className="upload-box mt-3",
                                multiple=True,
                            ),
                            html.Div(id="psi-csi-upload-status", className="status-line"),
                        ],
                        md=12,
                        className="panel",
                    )
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(result_table("psi-table", "Population Stability Index (Score PSI)"), md=6),
                    dbc.Col(result_table("csi-table", "Characteristic Stability Index (Variable CSI)"), md=6),
                ],
                className="g-3",
            ),
        ],
        className="tab-body",
    )


app.layout = dbc.Container(
    [
        dcc.Store(id="raw-data-store"),
        dcc.Store(id="manual-train-store"),
        dcc.Store(id="manual-test-store"),
        dcc.Store(id="manual-validation-store"),
        dcc.Store(id="split-store"),
        dcc.Store(id="bin-config-store", data={}),
        dcc.Store(id="interaction-store", data=[]),
        dcc.Store(id="nested-preview-store"),
        dcc.Store(id="confirmed-variable-store", data=[]),
        dcc.Store(id="model-store"),
        dcc.Store(id="scorecard-store"),
        dcc.Store(id="score-data-store"),
        dcc.Store(id="psi-csi-datasets-store", data={}),
        dcc.Download(id="project-download"),
        html.Div(
            [
                html.H1("Credit Scorecard Development Platform", className="app-title"),
                html.Div("Develop, validate, audit, and export production scorecards.", className="subtitle"),
            ],
            className="header",
        ),
        dcc.Tabs(
            id="main-tabs",
            value="tab-data",
            className="main-tabs",
            children=[
                dcc.Tab(label="1. Data Setup", value="tab-data", className="app-tab", selected_className="app-tab-selected", children=data_setup_tab()),
                dcc.Tab(label="2. Binning", value="tab-binning", className="app-tab", selected_className="app-tab-selected", children=binning_tab()),
                dcc.Tab(label="3. Variable Review", value="tab-variable-review", className="app-tab", selected_className="app-tab-selected", children=variable_review_tab()),
                dcc.Tab(label="4. Modeling", value="tab-modeling", className="app-tab", selected_className="app-tab-selected", children=modeling_tab()),
                dcc.Tab(label="5. PSI / CSI", value="tab-psi-csi", className="app-tab", selected_className="app-tab-selected", children=psi_csi_tab()),
                dcc.Tab(label="6. Reporting", value="tab-reporting", className="app-tab", selected_className="app-tab-selected", children=reporting_tab()),
            ],
        ),
    ],
    fluid=True,
)


def section_title(text: str):
    return html.H2(text, className="section-title")


def slider_block(label: str, slider_id: str, value: int):
    return html.Div(
        [
            dbc.Label(label),
            dcc.Slider(id=slider_id, min=0, max=100, step=5, value=value, marks={0: "0", 50: "50", 100: "100"}, tooltip={"placement": "bottom", "always_visible": True}),
        ],
        className="slider-block",
    )


def result_table(table_id: str, title: str):
    return html.Div(
        [
            html.H3(title, className="table-title"),
            dash_table.DataTable(
                id=table_id,
                page_size=8,
                style_table={"overflowX": "auto"},
                style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "7px", "textAlign": "left"},
                style_header={"backgroundColor": "#1f2937", "color": "white", "fontWeight": "bold"},
            ),
        ],
        className="panel table-panel",
    )


def splitframes_from_payload(split_payload: dict) -> SplitFrames:
    return SplitFrames(
        dataframe_from_json(split_payload["train"]),
        dataframe_from_json(split_payload["test"]),
        dataframe_from_json(split_payload["validation"]),
    )


def has_validation(split_payload: dict | None) -> bool:
    if not split_payload:
        return False
    validation = dataframe_from_json(split_payload.get("validation"))
    return validation is not None and not validation.empty


def split_dataset_items(splits: SplitFrames, include_validation: bool = True):
    items = [("Train", splits.train), ("Test", splits.test)]
    if include_validation and splits.validation is not None and not splits.validation.empty:
        items.append(("Validation", splits.validation))
    return items


def table_payload(df: pd.DataFrame):
    rounded = df.copy()
    for col in rounded.select_dtypes(include="number").columns:
        rounded[col] = rounded[col].round(6)
    return rounded.to_dict("records"), [{"name": col, "id": col} for col in rounded.columns]


def dataset_overview(df: pd.DataFrame):
    rows = [
        {"metric": "Rows", "value": f"{len(df):,}"},
        {"metric": "Columns", "value": f"{len(df.columns):,}"},
        {"metric": "Numeric Variables", "value": f"{len(df.select_dtypes(include='number').columns):,}"},
        {"metric": "Categorical Variables", "value": f"{len(df.select_dtypes(exclude='number').columns):,}"},
        {"metric": "Total Missing Cells", "value": f"{int(df.isna().sum().sum()):,}"},
    ]
    return rows, [{"name": col, "id": col} for col in ["metric", "value"]]


def variable_summary(df: pd.DataFrame):
    rows = []
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        row = {
            "variable": col,
            "type": "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical",
            "count": int(series.notna().sum()),
            "missing": missing,
            "missing_pct": round(missing / max(len(df), 1), 4),
            "unique": int(series.nunique(dropna=True)),
            "min": "",
            "max": "",
            "avg": "",
            "top_categories": "",
        }
        if pd.api.types.is_numeric_dtype(series):
            row["min"] = round(float(series.min()), 6) if series.notna().any() else ""
            row["max"] = round(float(series.max()), 6) if series.notna().any() else ""
            row["avg"] = round(float(series.mean()), 6) if series.notna().any() else ""
        else:
            counts = series.astype("object").where(series.notna(), "Missing").astype(str).value_counts(dropna=False).head(8)
            row["top_categories"] = "; ".join(f"{idx}: {val:,}" for idx, val in counts.items())
        rows.append(row)
    columns = [{"name": col, "id": col} for col in ["variable", "type", "count", "missing", "missing_pct", "unique", "min", "max", "avg", "top_categories"]]
    return rows, columns


def metric_chart(metrics: pd.DataFrame):
    if metrics is None or metrics.empty:
        return html.Div("Fit a model to see performance charts.", className="muted")
    bars = []
    for metric in ["auc", "gini", "ks"]:
        values = []
        max_value = max(float(metrics[metric].max()), 0.01)
        for _, row in metrics.iterrows():
            value = float(row[metric])
            values.append(
                html.Div(
                    [
                        html.Div(row["dataset"], className="metric-label"),
                        html.Div(
                            html.Div(style={"width": f"{100 * value / max_value:.1f}%"}, className="metric-fill"),
                            className="metric-track",
                        ),
                        html.Div(f"{value:.3f}", className="metric-value"),
                    ],
                    className="metric-row",
                )
            )
        bars.append(html.Div([html.H3(metric.upper(), className="table-title"), *values], className="panel compact-panel"))
    return dbc.Row([dbc.Col(item, md=4) for item in bars], className="g-3")


CHART_COLORS = {"Train": "#243b53", "Test": "#00a896", "Validation": "#ef476f"}


def figure_to_data_uri(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def data_uri_to_image_stream(data_uri: str) -> io.BytesIO:
    encoded = data_uri.split(",", 1)[1]
    return io.BytesIO(base64.b64decode(encoded))


def apply_chart_style(ax, title: str, subtitle: str | None = None):
    ax.set_title("")
    ax.set_facecolor("white")
    ax.grid(True, axis="y", color="#e8edf3", linewidth=0.9)
    ax.grid(True, axis="x", color="#f2f5f8", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#475569", labelsize=9)
    ax.set_axisbelow(True)


def add_figure_header(fig, title: str, subtitle: str | None = None):
    fig.text(0.06, 0.955, title, ha="left", va="top", fontsize=15, fontweight="bold", color="#0f172a")
    if subtitle:
        fig.text(0.06, 0.915, subtitle, ha="left", va="top", fontsize=10, color="#64748b")


def score_distribution_image(scores_payload: dict | None) -> str | None:
    if not scores_payload:
        return None
    frames = []
    for dataset, payload in scores_payload.items():
        df = dataframe_from_json(payload)
        if df is not None and not df.empty:
            temp = df[["score"]].copy()
            temp["dataset"] = dataset
            frames.append(temp)
    if not frames:
        return None
    order = {"Train": 0, "Test": 1, "Validation": 2}
    data = pd.concat(frames, ignore_index=True)
    min_score = int(np.floor(data["score"].min() / 10) * 10)
    max_score = int(np.ceil(data["score"].max() / 10) * 10)
    if min_score == max_score:
        max_score += 10
    bins = np.linspace(min_score, max_score, min(34, max(14, int((max_score - min_score) / 8))) + 1)
    rows = []
    for dataset, frame in sorted(data.groupby("dataset"), key=lambda item: order.get(item[0], 99)):
        counts, edges = np.histogram(frame["score"], bins=bins)
        pct = counts / max(len(frame), 1)
        centers = (edges[:-1] + edges[1:]) / 2
        rows.extend({"dataset": dataset, "score": center, "pct": value} for center, value in zip(centers, pct))
    plot_data = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(11.5, 4.7))
    for dataset, frame in sorted(plot_data.groupby("dataset"), key=lambda item: order.get(item[0], 99)):
        ax.plot(frame["score"], frame["pct"], color=CHART_COLORS.get(dataset, "#64748b"), linewidth=2.6, label=dataset)
        ax.fill_between(frame["score"], frame["pct"], color=CHART_COLORS.get(dataset, "#64748b"), alpha=0.08)
    apply_chart_style(ax, "Score Distribution", "Percent of accounts by integer score")
    add_figure_header(fig, "Score Distribution", "Percent of accounts by integer score")
    ax.set_xlabel("Score", fontsize=10, color="#334155")
    ax.set_ylabel("% of rows", fontsize=10, color="#334155")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 1.18), fontsize=9)
    fig.subplots_adjust(top=0.78, left=0.08, right=0.98, bottom=0.14)
    return figure_to_data_uri(fig)


def roc_curve_image(scores_payload: dict | None, metrics: pd.DataFrame | None) -> str | None:
    if not scores_payload:
        return None
    metric_lookup = {}
    if metrics is not None and not metrics.empty:
        metric_lookup = {row["dataset"]: float(row["auc"]) for _, row in metrics.iterrows()}
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    plotted = False
    for dataset in ["Train", "Test", "Validation"]:
        if dataset not in scores_payload:
            continue
        payload = scores_payload[dataset]
        df = dataframe_from_json(payload)
        if df is None or df.empty or df["target"].nunique() < 2:
            continue
        y_score = df["probability_bad"] if "probability_bad" in df.columns else -df["score"]
        fpr, tpr, _ = roc_curve(df["target"].astype(int), y_score)
        label = f"{dataset} AUC {metric_lookup.get(dataset, float('nan')):.3f}"
        ax.plot(fpr, tpr, color=CHART_COLORS.get(dataset, "#64748b"), linewidth=2.5, label=label)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.5, label="Random")
    apply_chart_style(ax, "ROC / AUC", "Model discrimination across samples")
    add_figure_header(fig, "ROC / AUC", "Model discrimination across samples")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate", fontsize=10, color="#334155")
    ax.set_ylabel("True Positive Rate", fontsize=10, color="#334155")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.subplots_adjust(top=0.80, left=0.10, right=0.98, bottom=0.13)
    return figure_to_data_uri(fig)


def variable_binning_image(summary: pd.DataFrame, title: str) -> str | None:
    if summary is None or summary.empty:
        return None
    data = summary.copy()
    data["bin"] = data["bin"].astype(str)
    x = np.arange(len(data))
    fig_width = max(9.0, min(14.0, 1.15 * len(data) + 5.2))
    fig, ax = plt.subplots(figsize=(fig_width, 5.9))
    ax.bar(x, data["goods"], color="#00a896", width=0.66, label="Goods")
    ax.bar(x, data["bads"], bottom=data["goods"], color="#ef476f", width=0.66, label="Bads")
    ax2 = ax.twinx()
    ax2.plot(x, data["bad_rate"], color="#243b53", linewidth=2.6, marker="o", markersize=5.5, label="Bad Rate")
    for idx, row in data.iterrows():
        ax.text(idx, row["total"] * 1.025, f"{int(row['total']):,}", ha="center", va="bottom", fontsize=8.5, color="#0f172a", fontweight="bold")
    total_iv = float(data["iv"].sum())
    apply_chart_style(ax, title, f"Total IV {total_iv:.4f}")
    add_figure_header(fig, title, f"Total IV {total_iv:.4f}")
    ax.set_ylabel("Count", fontsize=10, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels([short_label(value, 20) for value in data["bin"]], rotation=25, ha="right", fontsize=8.5)
    ax2.set_ylabel("Bad Rate", fontsize=10, color="#334155")
    ax2.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#cbd5e1")
    ax2.tick_params(colors="#475569", labelsize=9)
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.set_ylim(0, float(data["total"].max()) * 1.18)
    ax.legend(lines + lines2, labels + labels2, frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 1.20), fontsize=9)
    fig.subplots_adjust(top=0.76, left=0.08, right=0.90, bottom=0.22)
    return figure_to_data_uri(fig)


def svg_polyline(points: list[tuple[float, float]], color: str, class_name: str = ""):
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" class="{class_name}" />'


def svg_line(x1, y1, x2, y2, class_name: str, extra: str = ""):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" class="{class_name}" {extra}/>'


def svg_text(text: str, x, y, anchor: str = "middle", class_name: str = "svg-tick"):
    return f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" class="{class_name}">{text}</text>'


def svg_image(svg: str, class_name: str = "report-svg-chart"):
    return html.Img(src=f"data:image/svg+xml;utf8,{quote(svg)}", className=class_name)


def combined_score_distribution_chart(scores_payload: dict | None):
    image = score_distribution_image(scores_payload)
    if not image:
        return html.Div("Fit a model to see score distributions.", className="muted")
    return html.Div(html.Img(src=image, className="report-png-chart"), className="panel report-line-card")


def roc_curve_chart(scores_payload: dict | None, metrics: pd.DataFrame):
    image = roc_curve_image(scores_payload, metrics)
    if not image:
        return html.Div("Fit a model to see ROC curves.", className="muted")
    return html.Div(html.Img(src=image, className="report-png-chart report-roc-chart"), className="panel report-line-card")


def score_distribution_chart(scores_payload: dict | None):
    if not scores_payload:
        return html.Div("Fit a model to see score distributions.", className="muted")
    items = []
    for dataset, payload in scores_payload.items():
        df = dataframe_from_json(payload)
        if df is None or df.empty:
            continue
        counts = pd.cut(df["score"], bins=10).value_counts().sort_index()
        max_count = max(int(counts.max()), 1)
        bars = [
            html.Div(
                [
                    html.Div(f"{int(count):,}", className="bin-count"),
                    html.Div(className="dist-bar", style={"height": f"{max(8, 170 * int(count) / max_count)}px"}),
                    html.Div(str(label), className="bin-label", title=str(label)),
                ],
                className="dist-column",
            )
            for label, count in counts.items()
        ]
        items.append(
            html.Div(
                [
                    html.Div(dataset, className="simple-chart-title"),
                    html.Div(bars, className="dist-bars"),
                ],
                className="simple-chart",
            )
        )
    return dbc.Row([dbc.Col(item, md=4) for item in items], className="g-3")


def report_variable_sections(split_payload, interactions, model_payload):
    if not split_payload or not model_payload:
        return html.Div("Model variables will appear here after fitting.", className="muted")
    configs = model_payload.get("configs") or {}
    selected = model_payload.get("selected_variables") or list(configs.keys())
    target = split_payload["target"]
    splits = splitframes_from_payload(split_payload)
    include_validation = has_validation(split_payload)
    active_nested = selected_interactions(interactions, selected)
    materialized_splits, materialized_configs = materialize_nested_features(splits, target, {}, active_nested)
    merged_configs = dict(materialized_configs)
    merged_configs.update(configs)
    cards = []
    for variable in selected:
        if variable not in merged_configs:
            continue
        summaries = []
        chart_cols = []
        chart_width = 4 if include_validation else 6
        for dataset, frame in split_dataset_items(materialized_splits, include_validation):
            if variable not in frame.columns:
                continue
            summary = bin_summary(frame, variable, target, merged_configs[variable])
            display_summary = summary.copy()
            display_summary.insert(0, "dataset", dataset)
            summaries.append(display_summary)
            image = variable_binning_image(summary, f"{dataset}: {variable}")
            chart_cols.append(dbc.Col(html.Img(src=image, className="report-png-chart") if image else empty_chart(f"{dataset}: {variable}"), md=chart_width))
        if not summaries:
            continue
        cards.append(
            html.Div(
                [
                    html.Div(
                        [
                            html.H3(variable, className="report-variable-title"),
                        ],
                        className="report-variable-head",
                    ),
                    dbc.Row(chart_cols, className="chart-row inner-chart-row report-chart-grid"),
                ],
                className="panel report-variable-card",
            )
        )
    if not cards:
        return html.Div("No fitted variable binning details are available.", className="muted")
    return html.Div(cards, className="report-variable-list")


def review_variable_sections(split_payload, configs, interactions, confirmed):
    if not split_payload:
        return html.Div("Create or load a stratified split first.", className="muted")
    confirmed = confirmed or []
    if not confirmed:
        return html.Div("No variables are confirmed for modeling yet.", className="muted")
    selected = [item["name"] for item in confirmed]
    target = split_payload["target"]
    splits = splitframes_from_payload(split_payload)
    include_validation = has_validation(split_payload)
    active_nested = selected_interactions(interactions, selected)
    materialized_splits, materialized_configs = materialize_nested_features(splits, target, {}, active_nested)
    merged_configs = dict(materialized_configs)
    merged_configs.update(configs or {})
    cards = []
    for item in confirmed:
        variable = item["name"]
        if variable not in merged_configs:
            cards.append(html.Div(f"{variable} is confirmed but has no current binning config.", className="muted panel"))
            continue
        chart_width = 4 if include_validation else 6
        chart_cols = []
        matrix = nested_combination_matrix(variable, interactions or [])
        for dataset, frame in split_dataset_items(materialized_splits, include_validation):
            if variable not in frame.columns:
                continue
            summary = bin_summary(frame, variable, target, merged_configs[variable])
            image = variable_binning_image(summary, f"{dataset}: {variable}")
            chart_cols.append(dbc.Col(html.Img(src=image, className="report-png-chart") if image else empty_chart(f"{dataset}: {variable}"), md=chart_width))
        cards.append(
            html.Div(
                [
                    html.Div([html.H3(variable, className="report-variable-title")], className="report-variable-head"),
                    html.H3("How This Variable Was Built", className="table-title mt-2"),
                    binning_audit_block(variable, merged_configs[variable], interactions or []),
                    html.Div([html.H3("Final Nested Bin Matrix", className="table-title mt-3"), matrix], style={"display": "block"} if matrix is not None else {"display": "none"}),
                    dbc.Row(chart_cols, className="chart-row inner-chart-row report-chart-grid"),
                ],
                className="panel report-variable-card",
            )
        )
    return html.Div(cards, className="report-variable-list")


def binning_audit_block(variable: str, config: dict, interactions: list[dict]):
    interaction = next((item for item in interactions or [] if item.get("name") == variable), None)
    if interaction:
        return nested_audit_block(variable, config, interaction, interactions or [])

    rows = []
    if config.get("type") == "numeric":
        rows.append({"item": "type", "detail": "numeric"})
        if config.get("auto_bin_mode"):
            rows.append({"item": "auto bin mode", "detail": f"{config.get('auto_bin_mode')} / requested max {config.get('requested_bins')} bins / selected {config.get('selected_bins')} bins / selected IV {float(config.get('selected_iv', 0)):.4f} / max candidate IV {float(config.get('max_candidate_iv', config.get('selected_iv', 0))):.4f}"})
            if config.get("auto_bin_mode") in {"scorecard_tree", "scorecardpy_tree"}:
                rows.append({"item": "scorecard controls", "detail": f"minimum bin share {float(config.get('min_bin_share', 0.05)):.2%} / IV gain stop limit {float(config.get('stop_limit', 0.10)):.2f}"})
                trace = config.get("candidate_trace") or []
                if trace:
                    trace_parts = []
                    for item in trace[:8]:
                        gain = item.get("iv_gain_ratio")
                        gain_text = "n/a" if gain is None else f"{float(gain):.2f}"
                        trace_parts.append(
                            f"{item.get('actual_bins')} bins: IV {float(item.get('iv', 0)):.4f}, min share {float(item.get('min_bin_share', 0)):.1%}, gain {gain_text}"
                        )
                    trace_text = " | ".join(trace_parts)
                    rows.append({"item": "candidate search", "detail": trace_text})
        rows.append({"item": "cutoffs", "detail": ", ".join(format_edge(edge) for edge in deserialize_edges(config.get("edges", [])))})
    else:
        rows.append({"item": "type", "detail": "categorical"})
        if config.get("auto_bin_mode"):
            rows.append({"item": "auto bin mode", "detail": str(config.get("auto_bin_mode"))})
        rows.append({"item": "category order", "detail": " -> ".join(map(str, config.get("categories", [])))})
    merge_map = config.get("merge_map", {})
    if merge_map:
        for original, merged in merge_map.items():
            rows.append({"item": "merge", "detail": f"{original} -> {merged}"})
    else:
        rows.append({"item": "merge", "detail": "No merged bins"})

    return dash_table.DataTable(
        data=rows,
        columns=[{"name": "item", "id": "item"}, {"name": "detail", "id": "detail"}],
        page_size=12,
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "7px", "textAlign": "left", "whiteSpace": "normal", "height": "auto"},
        style_header={"backgroundColor": "#e5e7eb", "fontWeight": "bold"},
    )


def child_config_summary(config: dict) -> str:
    if config.get("type") == "numeric":
        return ", ".join(format_edge(edge) for edge in deserialize_edges(config.get("edges", [])))
    categories = list(map(str, config.get("categories", [])))
    return " -> ".join(categories[:8]) + (f" -> +{len(categories) - 8} more" if len(categories) > 8 else "")


def nested_audit_block(variable: str, config: dict, interaction: dict, interactions: list[dict]):
    parent_config = interaction.get("parent_config", {})
    parent_detail = ""
    if parent_config.get("type") == "numeric":
        parent_detail = ", ".join(format_edge(edge) for edge in deserialize_edges(parent_config.get("edges", [])))
    elif parent_config:
        parent_detail = " -> ".join(map(str, parent_config.get("categories", [])))

    children = nested_feature_children(interaction)
    summary_cards = html.Div(
        [
            html.Div([html.Div("Parent"), html.Strong(interaction.get("parent", "")), html.Small(parent_detail)], className="audit-summary-card"),
            html.Div([html.Div("Children"), html.Strong(", ".join(children) if children else interaction.get("child", "")), html.Small(f"{len(interaction.get('rules', []))} configured parent bins")], className="audit-summary-card"),
            html.Div([html.Div("Final Bins"), html.Strong(f"{len(config.get('categories', [])):,}"), html.Small("after nested rules and merges")], className="audit-summary-card"),
        ],
        className="audit-summary-grid",
    )

    rule_rows = []
    for idx, rule in enumerate(interaction.get("rules", []), start=1):
        child_config = rule.get("child_config", {})
        rule_rows.append(
            {
                "rule": f"Rule {idx}",
                "when_parent_bin_is": rule.get("parent_bin"),
                "then_bin_child": rule.get("child"),
                "child_binning": child_config_summary(child_config),
            }
        )
    rule_table = dash_table.DataTable(
        data=rule_rows,
        columns=[{"name": col, "id": col} for col in ["rule", "when_parent_bin_is", "then_bin_child", "child_binning"]],
        page_size=8,
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "8px", "textAlign": "left", "whiteSpace": "normal", "height": "auto"},
        style_header={"backgroundColor": "#1f2937", "color": "white", "fontWeight": "bold"},
    )

    merge_map = interaction.get("merge_map", {})
    merge_groups = {}
    for original, merged in merge_map.items():
        merge_groups.setdefault(str(merged), []).append(str(original))
    merge_rows = [{"final_bin": group, "merged_from": " + ".join(sorted(members)), "members": len(members)} for group, members in sorted(merge_groups.items())]
    merge_content = (
        dash_table.DataTable(
            data=merge_rows,
            columns=[{"name": col, "id": col} for col in ["final_bin", "members", "merged_from"]],
            page_size=8,
            style_table={"overflowX": "auto"},
            style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "8px", "textAlign": "left", "whiteSpace": "normal", "height": "auto"},
            style_header={"backgroundColor": "#1f2937", "color": "white", "fontWeight": "bold"},
        )
        if merge_rows
        else html.Div("No nested bin merges have been applied.", className="muted")
    )

    return html.Div(
        [
            summary_cards,
            html.Div([html.H3("Routing Rules", className="table-title"), rule_table], className="audit-section"),
            html.Div([html.H3("Merge Groups", className="table-title"), merge_content], className="audit-section"),
        ],
        className="nested-audit",
    )


def nested_combination_matrix(variable: str, interactions: list[dict]):
    interaction = next((item for item in interactions or [] if item.get("name") == variable), None)
    if not interaction:
        return None
    rows = []
    merge_map = interaction.get("merge_map", {})
    merge_members = {}
    for original, merged in merge_map.items():
        merge_members.setdefault(str(merged), []).append(str(original))
    for rule in interaction.get("rules", []):
        parent_bin = str(rule.get("parent_bin"))
        child_config = rule.get("child_config", {})
        if child_config.get("type") == "numeric":
            child_bins = [numeric_bin_label(left, right) for left, right in zip(deserialize_edges(child_config.get("edges", []))[:-1], deserialize_edges(child_config.get("edges", []))[1:])]
            child_bins.append("Missing")
        else:
            child_bins = list(map(str, child_config.get("categories", [])))
        for child_bin in child_bins:
            combined = f"{parent_bin} | {child_bin}"
            final_bin = merge_map.get(combined, combined)
            members = sorted(merge_members.get(str(final_bin), []))
            rows.append(
                {
                    "parent_bin": parent_bin,
                    "child_bin": child_bin,
                    "final_bin": final_bin,
                    "merged": "yes" if combined in merge_map else "no",
                    "merge_members": " + ".join(members) if members else "",
                }
            )
    if not rows:
        return None
    palette = ["#ecfdf5", "#eff6ff", "#fef3c7", "#fce7f3", "#ede9fe", "#f0fdfa", "#fff7ed", "#f1f5f9"]
    merged_bins = sorted({row["final_bin"] for row in rows if row["merged"] == "yes"})
    color_map = {name: palette[idx % len(palette)] for idx, name in enumerate(merged_bins)}
    style_data_conditional = []
    for final_bin, color in color_map.items():
        style_data_conditional.append(
            {
                "if": {"filter_query": f"{{final_bin}} = {json.dumps(final_bin)}"},
                "backgroundColor": color,
                "fontWeight": "bold",
                "color": "#0f172a",
            }
        )
    return dash_table.DataTable(
        data=rows,
        columns=[{"name": col, "id": col} for col in ["parent_bin", "child_bin", "final_bin", "merged", "merge_members"]],
        page_size=15,
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "7px", "textAlign": "left", "whiteSpace": "normal", "height": "auto"},
        style_cell_conditional=[
            {"if": {"column_id": "merge_members"}, "minWidth": "340px", "width": "420px", "maxWidth": "720px"},
            {"if": {"column_id": "merged"}, "width": "90px"},
        ],
        style_header={"backgroundColor": "#1f2937", "color": "white", "fontWeight": "bold"},
        style_data_conditional=style_data_conditional,
    )


def score_band_table(scores_payload: dict | None, cutoffs: list[float]):
    if not scores_payload:
        return [], []
    labels = ["Deep Subprime", "Subprime", "Near Prime", "Prime", "Super Prime"]
    bins = [-float("inf")] + sorted([float(x) for x in cutoffs]) + [float("inf")]
    rows = []
    for dataset, payload in scores_payload.items():
        scored = dataframe_from_json(payload)
        if scored is None or scored.empty:
            continue
        scored = scored.copy()
        scored["score_group"] = pd.cut(scored["score"], bins=bins, labels=labels, include_lowest=True)
        summary = (
            scored.groupby("score_group", observed=False)
            .agg(total=("target", "size"), bads=("target", "sum"), min_score=("score", "min"), max_score=("score", "max"), avg_score=("score", "mean"))
            .reset_index()
        )
        summary["goods"] = summary["total"] - summary["bads"]
        summary = summary.rename(columns={"score_group": "group"})
        summary = add_score_iv(summary)
        for _, row in summary.iterrows():
            rows.append(
                {
                    "dataset": dataset,
                    "group": str(row["group"]),
                    "total": int(row["total"]),
                    "goods": int(row["goods"]),
                    "bads": int(row["bads"]),
                    "bad_rate": round(float(row["bad_rate"]), 6) if pd.notna(row["bad_rate"]) else None,
                    "min_score": round(float(row["min_score"]), 2) if pd.notna(row["min_score"]) else None,
                    "max_score": round(float(row["max_score"]), 2) if pd.notna(row["max_score"]) else None,
                    "avg_score": round(float(row["avg_score"]), 2) if pd.notna(row["avg_score"]) else None,
                    "woe": round(float(row["woe"]), 6) if pd.notna(row["woe"]) else None,
                    "iv": round(float(row["iv"]), 6) if pd.notna(row["iv"]) else None,
                }
            )
    columns = [{"name": col, "id": col} for col in ["dataset", "group", "total", "goods", "bads", "bad_rate", "min_score", "max_score", "avg_score", "woe", "iv"]]
    return rows, columns


def score_group_series(scores: pd.Series, cutoffs: list[float]) -> pd.Series:
    labels = ["Deep Subprime", "Subprime", "Near Prime", "Prime", "Super Prime"]
    bins = [-float("inf")] + sorted([float(x) for x in cutoffs]) + [float("inf")]
    return pd.cut(scores, bins=bins, labels=labels, include_lowest=True).astype(str)


def build_scored_dataset_export(split_payload, interactions, model_payload, scorecard_payload, scores_payload, cutoffs: list[float]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    if not split_payload or not model_payload or not scorecard_payload or not scores_payload:
        raise ValueError("Fit a model and calculate score groups before exporting scored data.")
    if len(cutoffs) != 4 or any(value is None for value in cutoffs) or sorted(cutoffs) != list(cutoffs):
        raise ValueError("Score group cutoffs must be filled and increasing.")

    target = split_payload["target"]
    splits = splitframes_from_payload(split_payload)
    selected = model_payload.get("selected_variables") or list((model_payload.get("configs") or {}).keys())
    active_nested = selected_interactions(interactions, selected)
    materialized_splits, materialized_configs = materialize_nested_features(splits, target, {}, active_nested)
    merged_configs = dict(materialized_configs)
    merged_configs.update(model_payload.get("configs") or {})
    scorecard = dataframe_from_json(scorecard_payload)
    point_maps = {}
    for variable in selected:
        variable_rows = scorecard.loc[scorecard["variable"].eq(variable), ["bin", "points"]]
        if not variable_rows.empty:
            point_maps[variable] = dict(zip(variable_rows["bin"].astype(str), variable_rows["points"]))

    original_frames = {label: frame for label, frame in split_dataset_items(splits, has_validation(split_payload))}
    model_frames = {label: frame for label, frame in split_dataset_items(materialized_splits, has_validation(split_payload))}
    frames = {}
    for dataset, original in original_frames.items():
        scored = dataframe_from_json(scores_payload.get(dataset))
        if scored is None or scored.empty:
            continue
        out = original.reset_index(drop=True).copy()
        out.insert(0, "dataset_split", dataset)
        model_frame = model_frames[dataset].reset_index(drop=True)
        for variable in selected:
            if variable not in model_frame.columns or variable not in merged_configs:
                continue
            if variable not in out.columns:
                out[variable] = model_frame[variable].values
            bin_col = f"{variable}_model_bin"
            points_col = f"{variable}_points"
            out[bin_col] = bin_series(model_frame[variable], merged_configs[variable]).reset_index(drop=True)
            out[points_col] = out[bin_col].map(point_maps.get(variable, {})).fillna(0).astype(int)
        scored = scored.reset_index(drop=True)
        out["probability_bad"] = scored["probability_bad"].values if "probability_bad" in scored.columns else pd.NA
        out["raw_score"] = scored["raw_score"].values if "raw_score" in scored.columns else pd.NA
        out["final_score"] = scored["score"].values
        out["risk_group"] = score_group_series(out["final_score"], cutoffs)
        frames[dataset] = out
    if not frames:
        raise ValueError("No scored rows are available to export.")
    return frames, pd.concat(frames.values(), ignore_index=True)


def stability_index(expected_counts: pd.Series, actual_counts: pd.Series, eps: float = 1e-6) -> float:
    labels = expected_counts.index.union(actual_counts.index)
    expected = expected_counts.reindex(labels, fill_value=0).astype(float)
    actual = actual_counts.reindex(labels, fill_value=0).astype(float)
    expected_pct = expected / max(expected.sum(), eps)
    actual_pct = actual / max(actual.sum(), eps)
    expected_pct = expected_pct.clip(lower=eps)
    actual_pct = actual_pct.clip(lower=eps)
    return float(((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)).sum())


def score_rows_with_scorecard(df: pd.DataFrame, configs: dict, selected: list[str], scorecard: pd.DataFrame) -> pd.Series:
    intercept = scorecard.loc[scorecard["variable"].eq("Intercept"), "points"]
    scores = pd.Series(int(intercept.iloc[0]) if not intercept.empty else 0, index=df.index, dtype="float")
    for variable in selected:
        if variable not in df.columns or variable not in configs:
            continue
        variable_rows = scorecard.loc[scorecard["variable"].eq(variable), ["bin", "points"]]
        point_map = dict(zip(variable_rows["bin"].astype(str), variable_rows["points"]))
        scores = scores + bin_series(df[variable], configs[variable]).map(point_map).fillna(0).astype(float)
    return scores.round().astype(int)


def materialize_monitoring_frame(df: pd.DataFrame, split_payload, interactions, selected):
    target = split_payload["target"]
    empty = df.iloc[0:0].copy()
    active_nested = selected_interactions(interactions, selected)
    materialized, materialized_configs = materialize_nested_features(SplitFrames(df.copy(), empty, empty), target, {}, active_nested)
    return materialized.train, materialized_configs


def add_score_iv(summary: pd.DataFrame):
    data = summary.copy()
    total_goods = data["goods"].sum()
    total_bads = data["bads"].sum()
    use_smoothing = (data["goods"].eq(0) | data["bads"].eq(0)).any()
    goods = data["goods"] + (0.5 if use_smoothing else 0)
    bads = data["bads"] + (0.5 if use_smoothing else 0)
    data["bad_rate"] = data["bads"] / data["total"].replace(0, pd.NA)
    data["dist_good"] = goods / max(float(goods.sum() if use_smoothing else total_goods), 1e-12)
    data["dist_bad"] = bads / max(float(bads.sum() if use_smoothing else total_bads), 1e-12)
    data["woe"] = (data["dist_good"] / data["dist_bad"]).map(math.log)
    data["iv"] = (data["dist_good"] - data["dist_bad"]) * data["woe"]
    return data


def apply_points_offset(scorecard: pd.DataFrame, offset: float, active_variables: list[str]):
    adjusted = scorecard.copy()
    adjusted["raw_points"] = adjusted["points"]
    if not offset:
        adjusted["points_offset"] = 0
        return adjusted
    offset = float(offset)
    non_intercept = adjusted["variable"].ne("Intercept")
    adjusted["points_offset"] = 0.0
    adjusted.loc[non_intercept, "points"] = (adjusted.loc[non_intercept, "points"] + offset).round().astype(int)
    adjusted.loc[non_intercept, "points_offset"] = offset
    intercept_mask = adjusted["variable"].eq("Intercept")
    intercept_adjustment = -offset * len(active_variables)
    adjusted.loc[intercept_mask, "points"] = (adjusted.loc[intercept_mask, "points"] + intercept_adjustment).round().astype(int)
    adjusted.loc[intercept_mask, "points_offset"] = intercept_adjustment
    return adjusted


def scorecard_with_bin_details(scorecard: pd.DataFrame, interactions: list[dict] | None = None, configs: dict | None = None) -> pd.DataFrame:
    out = scorecard.copy()
    details = []
    interactions = interactions or []
    configs = configs or {}
    interaction_lookup = {item.get("name"): item for item in interactions}
    for _, row in out.iterrows():
        variable = row.get("variable")
        bin_label = str(row.get("bin"))
        detail = ""
        interaction = interaction_lookup.get(variable)
        if interaction:
            merge_map = interaction.get("merge_map", {})
            members = sorted(original for original, merged in merge_map.items() if str(merged) == bin_label)
            if members:
                detail = "Merged from: " + " ; ".join(members)
            else:
                detail = "Single nested combination"
        else:
            merge_map = (configs.get(variable, {}) if configs else {}).get("merge_map", {})
            members = sorted(original for original, merged in merge_map.items() if str(merged) == bin_label)
            if members:
                detail = "Merged from: " + " ; ".join(members)
        details.append(detail)
    out["bin_detail"] = details
    return out


def build_binning_export(split_payload, configs, interactions, confirmed, selected_variables):
    if not split_payload:
        raise ValueError("Create a split before exporting.")
    target = split_payload["target"]
    splits = splitframes_from_payload(split_payload)
    confirmed = confirmed or []
    configs = configs or {}
    selected = set(selected_variables or [item["name"] for item in confirmed])
    base_names = [item["name"] for item in confirmed if item["type"] == "base" and item["name"] in selected]
    interaction_names = {item["name"] for item in confirmed if item["type"] == "interaction" and item["name"] in selected}

    frames = {label: frame.copy() for label, frame in split_dataset_items(splits, has_validation(split_payload))}

    for variable in base_names:
        if variable not in configs:
            continue
        config = configs[variable]
        should_append = config.get("type") == "categorical" or bool(config.get("merge_map"))
        if should_append:
            for frame in frames.values():
                frame[f"{variable}_bin"] = bin_series(frame[variable], config)

    if interaction_names:
        interaction_splits, _ = materialize_nested_features(splits, target, {}, interactions or [])
        interaction_frames = {label: frame for label, frame in split_dataset_items(interaction_splits, has_validation(split_payload))}
        for name in interaction_names:
            for dataset in frames:
                if name in interaction_frames[dataset]:
                    frames[dataset][name] = interaction_frames[dataset][name]

    combined = []
    for dataset, frame in frames.items():
        out = frame.copy()
        out.insert(0, "dataset_split", dataset)
        combined.append(out)
    return frames, pd.concat(combined, ignore_index=True)


def materialize_nested_features(splits: SplitFrames, target: str, base_configs: dict, interactions: list[dict]):
    return add_interactions(splits, target, base_configs or {}, interactions or [])


def selected_interactions(interactions, selected_variables=None, confirmed=None):
    interactions = interactions or []
    if selected_variables is not None:
        active = set(selected_variables)
    else:
        active = {item["name"] for item in confirmed or [] if item.get("type") == "interaction"}
    if not active:
        return []
    required = set(active)
    lookup = {item["name"]: item for item in interactions}
    changed = True
    while changed:
        changed = False
        for name in list(required):
            item = lookup.get(name)
            if not item:
                continue
            rule_children = [rule.get("child") for rule in item.get("rules", []) if rule.get("child")]
            for dependency in [item.get("parent"), item.get("child"), *rule_children]:
                if dependency in lookup and dependency not in required:
                    required.add(dependency)
                    changed = True
    return [item for item in interactions if item["name"] in required]


def visible_interactions(interactions, selected_variables=None, confirmed=None):
    interactions = interactions or []
    if selected_variables is not None:
        active = set(selected_variables)
    else:
        active = {item["name"] for item in confirmed or [] if item.get("type") == "interaction"}
    return [item for item in interactions if item["name"] in active]


def nested_options_from_state(split_payload, interactions, selected_variables=None, confirmed=None):
    variables = (split_payload or {}).get("variables", [])
    options = [{"label": f"Original: {name}", "value": name} for name in variables]
    for item in visible_interactions(interactions, selected_variables, confirmed):
        depth = item.get("depth", 1)
        children = sorted({rule.get("child") for rule in item.get("rules", []) if rule.get("child")})
        child_hint = children[0] if len(children) == 1 else f"{len(children)} child variables"
        hint = f"{item.get('parent')} -> {child_hint}"
        options.append({"label": f"Nested L{depth}: {item['name']} ({hint})", "value": item["name"]})
    return options


def unique_output_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    counter = 1
    while True:
        candidate = path.with_name(f"{stem}_{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def interaction_depth(name: str, interactions: list[dict]) -> int:
    item = next((candidate for candidate in interactions or [] if candidate["name"] == name), None)
    return int(item.get("depth", 1)) if item else 0


def nested_feature_children(item: dict) -> list[str]:
    return sorted({rule.get("child") for rule in item.get("rules", []) if rule.get("child")})


def next_nested_feature_name(parent: str | None, interactions: list[dict] | None) -> str:
    base = nested_feature_name(parent)
    if not base:
        return ""
    existing = {item.get("name") for item in interactions or []}
    if base not in existing:
        return base
    counter = 2
    while f"{base}_{counter}" in existing:
        counter += 1
    return f"{base}_{counter}"


def compatible_nested_features(parent: str | None, interactions: list[dict] | None) -> list[dict]:
    return [item for item in interactions or [] if item.get("parent") == parent]


def auto_merge_name(prefix: str, bins: list[str] | None):
    bins = bins or []
    if not bins:
        return f"{prefix}_merged"
    token = "_".join(clean_feature_name(str(item))[:14] for item in bins[:2])
    if len(bins) > 2:
        token += f"_plus_{len(bins) - 2}"
    return clean_feature_name(f"{prefix}_{token}")[:80] or f"{prefix}_merged"


def lineage_text(item: dict):
    parts = [item.get("parent", "")]
    for rule in item.get("rules", []):
        parts.append(f"{rule.get('parent_bin')} -> {rule.get('child')}")
    return " | ".join(str(part) for part in parts if part)


def lineage_steps(item: dict, interactions: list[dict]):
    lookup = {candidate["name"]: candidate for candidate in interactions or []}
    steps = []
    parent = item.get("parent")
    if parent in lookup:
        steps.extend(lineage_steps(lookup[parent], interactions))
    else:
        steps.append({"kind": "source", "title": "Original parent", "body": parent})
    for idx, rule in enumerate(item.get("rules", []), start=1):
        child = rule.get("child")
        child_label = f"nested feature {child}" if child in lookup else f"original variable {child}"
        steps.append(
            {
                "kind": "rule",
                "title": f"Rule {idx}",
                "body": f"When {item.get('parent')} is {rule.get('parent_bin')}, bin {child_label}.",
            }
        )
    steps.append({"kind": "output", "title": "Creates", "body": item.get("name")})
    return steps


def parse_score_breaks(text: str | None):
    if not text:
        return []
    breaks = []
    for item in text.replace(";", ",").split(","):
        stripped = item.strip()
        if stripped:
            breaks.append(float(stripped))
    return sorted(set(breaks))


def format_score_break_list(values: list[float]) -> str:
    return ", ".join(format_score_edge(float(value)) for value in values)


def auto_score_edges(train_scores: pd.Series, bins: int):
    quantiles = np.linspace(0, 1, int(bins) + 1)
    edges = sorted(set(float(round(x)) for x in train_scores.quantile(quantiles).dropna()))
    if len(edges) < 2:
        edges = [float(round(train_scores.min())), float(round(train_scores.max()))]
    return [-float("inf")] + edges[1:-1] + [float("inf")]


def format_score_edge(value: float) -> str:
    if value == -float("inf"):
        return "-inf"
    if value == float("inf"):
        return "inf"
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:.2f}"


def score_bin_summary(scored: pd.DataFrame, edges: list[float]):
    labels = []
    for left, right in zip(edges[:-1], edges[1:]):
        left_label = format_score_edge(left)
        right_label = format_score_edge(right)
        labels.append(f"({left_label}, {right_label}]")
    binned = pd.cut(scored["score"], bins=edges, labels=labels, include_lowest=True)
    summary = (
        pd.DataFrame({"bin": binned.astype(str), "target": scored["target"].astype(int)})
        .groupby("bin", dropna=False)
        .agg(total=("target", "size"), bads=("target", "sum"))
        .reset_index()
    )
    summary["goods"] = summary["total"] - summary["bads"]
    return add_score_iv(summary)


@app.callback(
    Output("raw-data-store", "data"),
    Output("upload-status", "children"),
    Output("target-dropdown", "options"),
    Output("variable-dropdown", "options"),
    Output("dataset-overview-table", "data"),
    Output("dataset-overview-table", "columns"),
    Output("variable-summary-table", "data"),
    Output("variable-summary-table", "columns"),
    Input("upload-data", "contents"),
    State("upload-data", "filename"),
    prevent_initial_call=True,
)
def upload_data(contents, filename):
    try:
        df = parse_upload(contents, filename)
        options = [{"label": col, "value": col} for col in df.columns]
        status = f"Loaded {filename}: {len(df):,} rows and {len(df.columns):,} columns."
        overview_data, overview_cols = dataset_overview(df)
        summary_data, summary_cols = variable_summary(df)
        return dataframe_to_json(df), status, options, options, overview_data, overview_cols, summary_data, summary_cols
    except Exception as exc:
        empty_cols = []
        return no_update, f"Upload failed: {exc}", [], [], [], empty_cols, [], empty_cols


@app.callback(
    Output("project-download", "data"),
    Output("project-status", "children"),
    Input("save-project-button", "n_clicks"),
    State("raw-data-store", "data"),
    State("split-store", "data"),
    State("bin-config-store", "data"),
    State("interaction-store", "data"),
    State("nested-preview-store", "data"),
    State("confirmed-variable-store", "data"),
    State("model-store", "data"),
    State("scorecard-store", "data"),
    State("score-data-store", "data"),
    State("psi-csi-datasets-store", "data"),
    State("score-cutoff-1", "value"),
    State("score-cutoff-2", "value"),
    State("score-cutoff-3", "value"),
    State("score-cutoff-4", "value"),
    prevent_initial_call=True,
)
def save_project(_, raw_data, split_data, configs, interactions, preview, confirmed, model, scorecard, scores, psi_csi_datasets, c1, c2, c3, c4):
    project = {
        "version": 1,
        "saved_at": pd.Timestamp.now().isoformat(),
        "raw_data": raw_data,
        "split_data": split_data,
        "bin_configs": configs or {},
        "interactions": interactions or [],
        "nested_preview": preview,
        "confirmed_variables": confirmed or [],
        "model": model,
        "scorecard": scorecard,
        "scores": scores,
        "psi_csi_datasets": psi_csi_datasets or {},
        "score_cutoffs": [c1, c2, c3, c4],
    }
    filename = f"scorecard_project_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
    return dcc.send_string(json.dumps(project), filename), f"Project saved as {filename}."


@app.callback(
    Output("raw-data-store", "data", allow_duplicate=True),
    Output("split-store", "data", allow_duplicate=True),
    Output("bin-config-store", "data", allow_duplicate=True),
    Output("interaction-store", "data", allow_duplicate=True),
    Output("nested-preview-store", "data", allow_duplicate=True),
    Output("confirmed-variable-store", "data", allow_duplicate=True),
    Output("model-store", "data", allow_duplicate=True),
    Output("scorecard-store", "data", allow_duplicate=True),
    Output("score-data-store", "data", allow_duplicate=True),
    Output("psi-csi-datasets-store", "data", allow_duplicate=True),
    Output("score-cutoff-1", "value", allow_duplicate=True),
    Output("score-cutoff-2", "value", allow_duplicate=True),
    Output("score-cutoff-3", "value", allow_duplicate=True),
    Output("score-cutoff-4", "value", allow_duplicate=True),
    Output("project-status", "children", allow_duplicate=True),
    Input("load-project-upload", "contents"),
    State("load-project-upload", "filename"),
    prevent_initial_call=True,
)
def load_project(contents, filename):
    try:
        if not contents:
            raise ValueError("Choose a saved project JSON file.")
        _, encoded = contents.split(",", 1)
        project = json.loads(base64.b64decode(encoded).decode("utf-8"))
        cutoffs = project.get("score_cutoffs") or [580, 640, 700, 760]
        return (
            project.get("raw_data"),
            project.get("split_data"),
            project.get("bin_configs") or {},
            project.get("interactions") or [],
            project.get("nested_preview"),
            project.get("confirmed_variables") or [],
            project.get("model"),
            project.get("scorecard"),
            project.get("scores"),
            project.get("psi_csi_datasets") or {},
            cutoffs[0],
            cutoffs[1],
            cutoffs[2],
            cutoffs[3],
            f"Loaded project {filename}.",
        )
    except Exception as exc:
        return no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, f"Project load failed: {exc}"


@app.callback(
    Output("target-dropdown", "options", allow_duplicate=True),
    Output("target-dropdown", "value", allow_duplicate=True),
    Output("variable-dropdown", "options", allow_duplicate=True),
    Output("variable-dropdown", "value", allow_duplicate=True),
    Output("dataset-overview-table", "data", allow_duplicate=True),
    Output("dataset-overview-table", "columns", allow_duplicate=True),
    Output("variable-summary-table", "data", allow_duplicate=True),
    Output("variable-summary-table", "columns", allow_duplicate=True),
    Output("active-variable", "options", allow_duplicate=True),
    Output("active-variable", "value", allow_duplicate=True),
    Input("raw-data-store", "data"),
    Input("split-store", "data"),
    prevent_initial_call=True,
)
def restore_loaded_project_controls(raw_payload, split_payload):
    if not raw_payload:
        if split_payload:
            variables = (split_payload or {}).get("variables") or []
            active_options = [{"label": col, "value": col} for col in variables]
            active_value = variables[0] if variables else None
            return no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, active_options, active_value
        return [], None, [], [], [], [], [], [], [], None
    df = dataframe_from_json(raw_payload)
    if df is None or df.empty:
        return [], None, [], [], [], [], [], [], [], None
    all_options = [{"label": col, "value": col} for col in df.columns]
    target = (split_payload or {}).get("target")
    variables = (split_payload or {}).get("variables") or [col for col in df.columns if col != target]
    variable_options = [{"label": col, "value": col} for col in df.columns]
    active_options = [{"label": col, "value": col} for col in variables]
    active_value = variables[0] if variables else None
    overview_data, overview_cols = dataset_overview(df)
    summary_data, summary_cols = variable_summary(df)
    return all_options, target, variable_options, variables, overview_data, overview_cols, summary_data, summary_cols, active_options, active_value


def parse_optional_upload(contents, filename):
    if not contents:
        return None
    return parse_upload(contents, filename)


@app.callback(
    Output("manual-train-store", "data"),
    Output("manual-test-store", "data"),
    Output("manual-validation-store", "data"),
    Output("manual-target-dropdown", "options"),
    Output("manual-variable-dropdown", "options"),
    Output("manual-split-status", "children"),
    Input("train-upload", "contents"),
    Input("test-upload", "contents"),
    Input("validation-upload", "contents"),
    State("train-upload", "filename"),
    State("test-upload", "filename"),
    State("validation-upload", "filename"),
    prevent_initial_call=True,
)
def load_manual_split_files(train_contents, test_contents, validation_contents, train_name, test_name, validation_name):
    try:
        train = parse_optional_upload(train_contents, train_name)
        test = parse_optional_upload(test_contents, test_name)
        validation = parse_optional_upload(validation_contents, validation_name)
        if train is None:
            return no_update, no_update, no_update, [], [], "Upload Train and Test files to prepare a manual split."
        if test is None:
            options = [{"label": col, "value": col} for col in train.columns]
            return dataframe_to_json(train), no_update, no_update, options, options, f"Loaded Train {len(train):,} rows. Upload Test file to continue."
        common = set(train.columns).intersection(test.columns)
        if validation is not None:
            common = common.intersection(validation.columns)
        common = list(train.columns.intersection(common))
        options = [{"label": col, "value": col} for col in common]
        messages = [f"Train {len(train):,} rows", f"Test {len(test):,} rows"]
        if validation is not None:
            messages.append(f"Validation {len(validation):,} rows")
        return dataframe_to_json(train), dataframe_to_json(test), dataframe_to_json(validation) if validation is not None else None, options, options, "Loaded manual files: " + " | ".join(messages)
    except Exception as exc:
        return no_update, no_update, no_update, [], [], f"Manual file load failed: {exc}"


@app.callback(
    Output("manual-variable-dropdown", "value"),
    Input("manual-target-dropdown", "value"),
    State("manual-variable-dropdown", "options"),
)
def default_manual_variables(target, options):
    if not target or not options:
        return []
    return [item["value"] for item in options if item["value"] != target]


@app.callback(
    Output("variable-dropdown", "value"),
    Input("target-dropdown", "value"),
    State("variable-dropdown", "options"),
)
def default_variables(target, options):
    if not target or not options:
        return []
    return [item["value"] for item in options if item["value"] != target]


@app.callback(
    Output("validation-slider-col", "style"),
    Input("include-validation", "value"),
)
def toggle_validation_slider(include_validation):
    return {} if "yes" in (include_validation or []) else {"display": "none"}


@app.callback(
    Output("train-slider", "value"),
    Output("test-slider", "value"),
    Output("validation-slider", "value"),
    Input("include-validation", "value"),
    Input("train-slider", "value"),
    Input("test-slider", "value"),
)
def sync_split_sliders(include_validation, train_pct, test_pct):
    trigger = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else ""
    use_validation = "yes" in (include_validation or [])
    if use_validation:
        if trigger == "include-validation":
            return 60, 20, 20
        train_pct = int(train_pct or 60)
        test_pct = int(test_pct or 20)
        validation_pct = max(0, 100 - train_pct - test_pct)
        return train_pct, test_pct, validation_pct
    if trigger == "include-validation":
        return 70, 30, 0
    if trigger == "test-slider":
        test_pct = max(0, min(int(test_pct or 30), 100))
        return 100 - test_pct, test_pct, 0
    train_pct = max(0, min(int(train_pct or 70), 100))
    return train_pct, 100 - train_pct, 0


@app.callback(
    Output("split-store", "data"),
    Output("split-status", "children"),
    Output("active-variable", "options"),
    Output("active-variable", "value"),
    Input("split-button", "n_clicks"),
    State("raw-data-store", "data"),
    State("target-dropdown", "value"),
    State("variable-dropdown", "value"),
    State("include-validation", "value"),
    State("train-slider", "value"),
    State("test-slider", "value"),
    State("validation-slider", "value"),
    State("split-seed", "value"),
    prevent_initial_call=True,
)
def create_split(_, raw_payload, target, variables, include_validation, train_pct, test_pct, validation_pct, seed):
    try:
        df = dataframe_from_json(raw_payload)
        if df is None or not target or not variables:
            raise ValueError("Upload data, choose target, and select variables first.")
        use_validation = "yes" in (include_validation or [])
        if use_validation:
            if train_pct + test_pct + validation_pct != 100:
                raise ValueError("Train, Test, and Validation percentages must sum to 100.")
        else:
            validation_pct = 0
            test_pct = 100 - int(train_pct)
            if test_pct <= 0:
                raise ValueError("Train percentage must be below 100 when no validation set is used.")
        random_state = int(seed if seed is not None else 42)
        splits = stratified_split(df, target, train_pct, test_pct, validation_pct, random_state=random_state)
        payload = {
            "target": target,
            "variables": variables,
            "seed": random_state,
            "has_validation": use_validation,
            "train": dataframe_to_json(splits.train),
            "test": dataframe_to_json(splits.test),
            "validation": dataframe_to_json(splits.validation),
        }
        rates = [
            f"Seed {random_state}",
            f"Train {len(splits.train):,} rows, bad rate {splits.train[target].mean():.2%}",
            f"Test {len(splits.test):,} rows, bad rate {splits.test[target].mean():.2%}",
        ]
        if use_validation:
            rates.append(f"Validation {len(splits.validation):,} rows, bad rate {splits.validation[target].mean():.2%}")
        options = [{"label": col, "value": col} for col in variables]
        return payload, " | ".join(rates), options, variables[0] if variables else None
    except Exception as exc:
        return no_update, f"Split failed: {exc}", no_update, no_update


@app.callback(
    Output("split-store", "data", allow_duplicate=True),
    Output("manual-split-status", "children", allow_duplicate=True),
    Output("active-variable", "options", allow_duplicate=True),
    Output("active-variable", "value", allow_duplicate=True),
    Input("manual-split-button", "n_clicks"),
    State("manual-train-store", "data"),
    State("manual-test-store", "data"),
    State("manual-validation-store", "data"),
    State("manual-target-dropdown", "value"),
    State("manual-variable-dropdown", "value"),
    prevent_initial_call=True,
)
def create_manual_split(_, train_payload, test_payload, validation_payload, target, variables):
    try:
        train = dataframe_from_json(train_payload)
        test = dataframe_from_json(test_payload)
        validation = dataframe_from_json(validation_payload) if validation_payload else pd.DataFrame(columns=train.columns if train is not None else [])
        if train is None or test is None:
            raise ValueError("Upload Train and Test datasets first.")
        if not target or not variables:
            raise ValueError("Choose target and variables for the uploaded datasets.")
        for label, frame in [("Train", train), ("Test", test), ("Validation", validation)]:
            if frame.empty and label == "Validation":
                continue
            missing = [col for col in [target, *variables] if col not in frame.columns]
            if missing:
                raise ValueError(f"{label} is missing columns: {', '.join(missing)}")
            frame[target] = normalize_target(frame[target])
        payload = {
            "target": target,
            "variables": variables,
            "seed": None,
            "has_validation": not validation.empty,
            "manual_split": True,
            "train": dataframe_to_json(train.reset_index(drop=True)),
            "test": dataframe_to_json(test.reset_index(drop=True)),
            "validation": dataframe_to_json(validation.reset_index(drop=True)),
        }
        rates = [
            "Manual split",
            f"Train {len(train):,} rows, bad rate {train[target].mean():.2%}",
            f"Test {len(test):,} rows, bad rate {test[target].mean():.2%}",
        ]
        if not validation.empty:
            rates.append(f"Validation {len(validation):,} rows, bad rate {validation[target].mean():.2%}")
        options = [{"label": col, "value": col} for col in variables]
        return payload, " | ".join(rates), options, variables[0] if variables else None
    except Exception as exc:
        return no_update, f"Manual split failed: {exc}", no_update, no_update


@app.callback(
    Output("bin-config-store", "data"),
    Output("bin-status", "children"),
    Input("auto-bin-button", "n_clicks"),
    Input("manual-bin-button", "n_clicks"),
    State("split-store", "data"),
    State("active-variable", "value"),
    State("max-bins", "value"),
    State("base-exact-bins", "value"),
    State("manual-edges", "value"),
    State("bin-config-store", "data"),
    prevent_initial_call=True,
)
def update_bins(auto_clicks, manual_clicks, split_payload, variable, max_bins, exact_bins_value, manual_edges, configs):
    try:
        if not split_payload or not variable:
            raise ValueError("Create a split and choose a variable first.")
        train = dataframe_from_json(split_payload["train"])
        target = split_payload["target"]
        configs = configs or {}
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]
        mirror_text = "Test and Validation" if has_validation(split_payload) else "Test"
        if trigger == "auto-bin-button":
            exact_bins = "yes" in (exact_bins_value or [])
            configs[variable] = auto_bin(
                train,
                variable,
                target,
                int(max_bins or 8),
                exact_bins=exact_bins,
                min_bin_share=0.05,
                stop_limit=0.10,
            )
            if configs[variable].get("type") == "numeric":
                if exact_bins:
                    mode = f"exact {configs[variable].get('selected_bins')} bins"
                else:
                    mode = f"scorecard tree search selected {configs[variable].get('selected_bins')} of max {configs[variable].get('requested_bins')} bins (IV {configs[variable].get('selected_iv', 0):.4f})"
            else:
                mode = "categorical bad-rate ordering"
            return configs, f"Auto-binned {variable} using {mode}. {mirror_text} now use the same boundaries."
        if variable not in configs:
            configs[variable] = auto_bin(
                train,
                variable,
                target,
                int(max_bins or 8),
                exact_bins=("yes" in (exact_bins_value or [])),
                min_bin_share=0.05,
                stop_limit=0.10,
            )
        configs[variable]["type"] = "numeric"
        configs[variable]["edges"] = parse_edges(manual_edges or "")
        return configs, f"Applied manual boundaries for {variable} and mirrored them to {mirror_text}."
    except Exception as exc:
        return no_update, f"Binning failed: {exc}"


@app.callback(
    Output("confirmed-variable-store", "data", allow_duplicate=True),
    Output("interaction-store", "data", allow_duplicate=True),
    Output("binning-reset-status", "children"),
    Input("clear-confirmed-button", "n_clicks"),
    prevent_initial_call=True,
)
def clear_confirmed_variables(_):
    return [], [], "Removed all confirmed workspace variables. Existing base bin definitions are still available."


@app.callback(
    Output("bin-config-store", "data", allow_duplicate=True),
    Output("interaction-store", "data", allow_duplicate=True),
    Output("nested-preview-store", "data", allow_duplicate=True),
    Output("confirmed-variable-store", "data", allow_duplicate=True),
    Output("model-store", "data", allow_duplicate=True),
    Output("scorecard-store", "data", allow_duplicate=True),
    Output("score-data-store", "data", allow_duplicate=True),
    Output("binning-reset-status", "children", allow_duplicate=True),
    Input("reset-binning-button", "n_clicks"),
    prevent_initial_call=True,
)
def reset_binning_workspace(_):
    return {}, [], None, [], None, None, None, "Reset binning configs, nested features, confirmed variables, and fitted model outputs."


@app.callback(
    Output("confirmed-variable-store", "data"),
    Output("bin-status", "children", allow_duplicate=True),
    Input("confirm-base-button", "n_clicks"),
    State("active-variable", "value"),
    State("bin-config-store", "data"),
    State("confirmed-variable-store", "data"),
    prevent_initial_call=True,
)
def confirm_base_variable(_, variable, configs, confirmed):
    try:
        if not variable or not configs or variable not in configs:
            raise ValueError("Bin the active variable before confirming it.")
        confirmed = confirmed or []
        entry = {"type": "base", "name": variable}
        if entry not in confirmed:
            confirmed.append(entry)
        return confirmed, f"Confirmed {variable} for modeling."
    except Exception as exc:
        return no_update, f"Confirm failed: {exc}"


@app.callback(
    Output("manual-edges", "value"),
    Input("active-variable", "value"),
    State("bin-config-store", "data"),
)
def show_edges(variable, configs):
    if not variable or not configs or variable not in configs or configs[variable].get("type") != "numeric":
        return ""
    return ", ".join(format_edge(x) for x in configs[variable]["edges"])


@app.callback(
    Output("train-bin-chart", "children"),
    Output("test-bin-chart", "children"),
    Input("active-variable", "value"),
    Input("bin-config-store", "data"),
    State("split-store", "data"),
)
def refresh_charts(variable, configs, split_payload):
    if not variable or not split_payload or not configs or variable not in configs:
        return empty_chart("Train"), empty_chart("Test")
    train = dataframe_from_json(split_payload["train"])
    test = dataframe_from_json(split_payload["test"])
    target = split_payload["target"]
    config = configs[variable]
    train_summary = bin_summary(train, variable, target, config)
    test_summary = bin_summary(test, variable, target, config)
    return simple_bin_chart(train_summary, f"Train: {variable}"), simple_bin_chart(test_summary, f"Test: {variable}")


@app.callback(
    Output("parent-bin", "options"),
    Input("parent-variable", "value"),
    Input("bin-config-store", "data"),
    Input("interaction-store", "data"),
    Input("confirmed-variable-store", "data"),
    State("split-store", "data"),
)
def refresh_parent_bins(parent, configs, interactions, confirmed, split_payload):
    if not parent or not split_payload:
        return []
    target = split_payload["target"]
    splits = splitframes_from_payload(split_payload)
    active_nested = selected_interactions(interactions, None, confirmed)
    materialized_splits, materialized_configs = materialize_nested_features(splits, target, configs or {}, active_nested)
    if parent not in materialized_configs:
        return []
    summary = bin_summary(materialized_splits.train, parent, target, materialized_configs[parent])
    return [{"label": row["bin"], "value": row["bin"]} for _, row in summary.iterrows()]


@app.callback(
    Output("merge-base-bins", "options"),
    Input("active-variable", "value"),
    Input("bin-config-store", "data"),
    State("split-store", "data"),
)
def refresh_base_merge_bins(variable, configs, split_payload):
    if not variable or not configs or variable not in configs or not split_payload:
        return []
    train = dataframe_from_json(split_payload["train"])
    target = split_payload["target"]
    summary = bin_summary(train, variable, target, configs[variable])
    return [{"label": row["bin"], "value": row["bin"]} for _, row in summary.iterrows()]


@app.callback(
    Output("parent-variable", "options"),
    Output("child-variable", "options"),
    Input("split-store", "data"),
    Input("interaction-store", "data"),
    Input("confirmed-variable-store", "data"),
)
def refresh_nested_variable_options(split_payload, interactions, confirmed):
    options = nested_options_from_state(split_payload, interactions, None, confirmed)
    return options, options


@app.callback(
    Output("bin-config-store", "data", allow_duplicate=True),
    Output("merge-base-status", "children"),
    Input("merge-base-button", "n_clicks"),
    State("active-variable", "value"),
    State("merge-base-bins", "value"),
    State("merge-base-name", "value"),
    State("bin-config-store", "data"),
    prevent_initial_call=True,
)
def apply_base_bin_merge(_, variable, bins_to_merge, group_name, configs):
    try:
        if not variable or not configs or variable not in configs:
            raise ValueError("Choose and bin an active variable first.")
        if not bins_to_merge or len(bins_to_merge) < 2:
            raise ValueError("Choose at least two bins to merge.")
        clean_name = clean_feature_name(group_name) or auto_merge_name(variable, bins_to_merge)
        config = configs[variable]
        merge_map = dict(config.get("merge_map", {}))
        for bin_label in bins_to_merge:
            merge_map[str(bin_label)] = clean_name
        config["merge_map"] = merge_map
        return configs, f"Merged {len(bins_to_merge)} bins into {clean_name} for {variable}."
    except Exception as exc:
        return no_update, f"Merge failed: {exc}"


@app.callback(
    Output("unmerge-base-group", "options"),
    Output("merge-base-map", "children"),
    Input("active-variable", "value"),
    Input("bin-config-store", "data"),
)
def render_base_merge_map(variable, configs):
    if not variable or not configs or variable not in configs or not configs[variable].get("merge_map"):
        return [], html.Div("No merged base bins yet.", className="muted")
    merge_map = configs[variable]["merge_map"]
    groups = sorted(set(merge_map.values()))
    rows = [{"merged_group": group, "original_bin": original} for original, group in sorted(merge_map.items(), key=lambda pair: (pair[1], pair[0]))]
    table = dash_table.DataTable(
        data=rows,
        columns=[{"name": col, "id": col} for col in ["merged_group", "original_bin"]],
        page_size=8,
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "7px", "textAlign": "left"},
        style_header={"backgroundColor": "#e5e7eb", "fontWeight": "bold"},
    )
    return [{"label": group, "value": group} for group in groups], table


@app.callback(
    Output("bin-config-store", "data", allow_duplicate=True),
    Output("merge-base-status", "children", allow_duplicate=True),
    Input("unmerge-base-button", "n_clicks"),
    State("active-variable", "value"),
    State("unmerge-base-group", "value"),
    State("bin-config-store", "data"),
    prevent_initial_call=True,
)
def unmerge_base_group(_, variable, group, configs):
    try:
        if not variable or not group or not configs or variable not in configs:
            raise ValueError("Choose an active variable and merged group to unmerge.")
        config = configs[variable]
        if not config.get("merge_map"):
            raise ValueError("No merge map found for this variable.")
        before = len(config["merge_map"])
        config["merge_map"] = {original: merged for original, merged in config["merge_map"].items() if merged != group}
        removed = before - len(config["merge_map"])
        if not config["merge_map"]:
            config.pop("merge_map", None)
        return configs, f"Unmerged {removed} bins from {group} for {variable}."
    except Exception as exc:
        return no_update, f"Unmerge failed: {exc}"


@app.callback(
    Output("nested-preview-store", "data"),
    Output("interaction-status", "children"),
    Output("child-manual-edges", "value"),
    Input("preview-interaction-button", "n_clicks"),
    Input("child-manual-bin-button", "n_clicks"),
    State("split-store", "data"),
    State("bin-config-store", "data"),
    State("interaction-store", "data"),
    State("parent-variable", "value"),
    State("parent-bin", "value"),
    State("child-variable", "value"),
    State("nested-feature-mode", "value"),
    State("nested-feature-workspace", "value"),
    State("child-max-bins", "value"),
    State("child-exact-bins", "value"),
    State("child-manual-edges", "value"),
    State("nested-feature-name", "value"),
    State("nested-preview-store", "data"),
    prevent_initial_call=True,
)
def preview_interaction(auto_clicks, manual_clicks, split_payload, configs, interactions, parent, parent_bin, child, feature_mode, feature_workspace, child_max_bins, child_exact_bins_value, child_manual_edges, feature_name, current_preview):
    try:
        if not split_payload or not parent or not parent_bin or not child:
            raise ValueError("Choose parent, parent bin, and child.")
        if parent == child:
            raise ValueError("Parent and child must be different variables.")
        splits = splitframes_from_payload(split_payload)
        target = split_payload["target"]
        materialized_splits, materialized_configs = materialize_nested_features(splits, target, configs or {}, interactions or [])
        if parent not in materialized_configs:
            raise ValueError("Bin the parent variable or create the parent nested feature first.")
        if child not in materialized_splits.train.columns:
            raise ValueError("Child variable is not available in the current data.")
        train_slice = slice_parent_bin(materialized_splits.train, parent, materialized_configs[parent], parent_bin)
        if len(train_slice) < 20 or train_slice[target].nunique() < 2:
            raise ValueError("Selected parent bin needs at least 20 rows and both target classes for child binning.")
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]
        if trigger == "child-manual-bin-button":
            if not pd.api.types.is_numeric_dtype(train_slice[child]):
                raise ValueError("Manual numeric breaklists can only be used when the child source is numeric. For categorical or existing nested child features, use merge/unmerge bins.")
            child_config = {"type": "numeric", "edges": parse_edges(child_manual_edges or ""), "categories": [], "label": child}
            action = "Applied child boundaries"
        else:
            child_config = auto_bin(
                train_slice,
                child,
                target,
                int(child_max_bins or 8),
                exact_bins=("yes" in (child_exact_bins_value or [])),
                min_bin_share=0.05,
                stop_limit=0.10,
            )
            action = "Auto-binned child"
        existing_names = {item.get("name") for item in compatible_nested_features(parent, interactions or [])}
        if clean_feature_name(feature_name):
            name = clean_feature_name(feature_name)
        elif feature_mode == "new":
            name = feature_workspace if feature_workspace and feature_workspace not in existing_names else next_nested_feature_name(parent, interactions or [])
        elif feature_workspace in existing_names:
            name = feature_workspace
        else:
            name = nested_feature_name(parent) if nested_feature_name(parent) in existing_names else next_nested_feature_name(parent, interactions or [])
        auto_name = name
        depth = max(interaction_depth(parent, interactions or []), interaction_depth(child, interactions or [])) + 1
        preview = {
            "name": name,
            "auto_name": auto_name,
            "depth": depth,
            "parent": parent,
            "parent_config": materialized_configs[parent],
            "child": child,
            "rules": [{"parent_bin": parent_bin, "child": child, "child_config": child_config}],
        }
        edge_text = ", ".join(format_edge(x) for x in child_config["edges"]) if child_config.get("type") == "numeric" else ""
        return preview, f"{action}: {child} inside {parent} = {parent_bin}. Current child edges: {edge_text or 'categorical bins'}.", edge_text
    except Exception as exc:
        return no_update, f"Nested preview failed: {exc}", no_update


@app.callback(
    Output("nested-feature-name", "value"),
    Input("parent-variable", "value"),
    Input("parent-bin", "value"),
    Input("child-variable", "value"),
    State("nested-feature-name", "value"),
)
def suggest_nested_feature_name(parent, parent_bin, child, current):
    return current or ""


@app.callback(
    Output("nested-feature-workspace", "options"),
    Output("nested-feature-workspace", "value"),
    Output("nested-workspace-summary", "children"),
    Input("parent-variable", "value"),
    Input("nested-feature-mode", "value"),
    Input("interaction-store", "data"),
    State("nested-feature-workspace", "value"),
)
def refresh_nested_workspace(parent, mode, interactions, current):
    if not parent:
        return [], None, html.Div("Choose a parent source first.", className="muted")
    compatible = compatible_nested_features(parent, interactions or [])
    existing_options = []
    for item in compatible:
        children = nested_feature_children(item)
        child_text = children[0] if len(children) == 1 else f"{len(children)} children"
        existing_options.append({"label": f"{item['name']} ({len(item.get('rules', []))} rules, {child_text})", "value": item["name"]})
    if mode == "new":
        suggested = next_nested_feature_name(parent, interactions or [])
        options = [{"label": f"Create {suggested}", "value": suggested}]
        summary = html.Div([html.Strong("Creating: "), html.Span(suggested), html.Div("A new parent-level nested variable will be created.", className="muted")])
        return options, suggested, summary
    if existing_options:
        existing_values = {item["value"] for item in existing_options}
        value = current if current in existing_values else existing_options[-1]["value"]
        selected = next((item for item in compatible if item.get("name") == value), None)
        rules = selected.get("rules", []) if selected else []
        rule_lines = [html.Div(f"{rule.get('parent_bin')} -> {rule.get('child')}", className="muted") for rule in rules[:4]]
        if len(rules) > 4:
            rule_lines.append(html.Div(f"+ {len(rules) - 4} more rules", className="muted"))
        summary = html.Div([html.Strong("Adding to: "), html.Span(value), *rule_lines])
        return existing_options, value, summary
    suggested = next_nested_feature_name(parent, interactions or [])
    options = [{"label": f"Create {suggested}", "value": suggested}]
    summary = html.Div([html.Strong("No existing workspace. "), html.Span(f"Creating {suggested}.")])
    return options, suggested, summary


@app.callback(
    Output("nested-train-chart", "children"),
    Output("nested-test-chart", "children"),
    Output("nested-train-table", "data"),
    Output("nested-train-table", "columns"),
    Output("nested-test-table", "data"),
    Output("nested-test-table", "columns"),
    Input("nested-preview-store", "data"),
    Input("parent-variable", "value"),
    Input("parent-bin", "value"),
    Input("child-variable", "value"),
    State("interaction-store", "data"),
    State("split-store", "data"),
)
def render_nested_preview(preview, parent, parent_bin, child, interactions, split_payload):
    if not preview or not split_payload or not parent or not parent_bin or not child:
        return empty_chart("Nested Train"), empty_chart("Nested Test"), [], [], [], []
    rule = preview["rules"][-1]
    if preview.get("parent") != parent or rule.get("parent_bin") != parent_bin or rule.get("child") != child:
        return empty_chart("Nested Train"), empty_chart("Nested Test"), [], [], [], []
    splits = splitframes_from_payload(split_payload)
    target = split_payload["target"]
    materialized_splits, _ = materialize_nested_features(splits, target, {}, interactions or [])
    train_slice = slice_parent_bin(materialized_splits.train, preview["parent"], preview["parent_config"], rule["parent_bin"])
    test_slice = slice_parent_bin(materialized_splits.test, preview["parent"], preview["parent_config"], rule["parent_bin"])
    train_summary = bin_summary(train_slice, rule["child"], target, rule["child_config"])
    test_summary = bin_summary(test_slice, rule["child"], target, rule["child_config"]) if len(test_slice) else pd.DataFrame(columns=train_summary.columns)
    train_data, train_cols = table_payload(train_summary)
    test_data, test_cols = table_payload(test_summary)
    return (
        simple_bin_chart(train_summary, f"Nested Train: {rule['child']} inside {rule['parent_bin']}"),
        simple_bin_chart(test_summary, f"Nested Test: {rule['child']} inside {rule['parent_bin']}"),
        train_data,
        train_cols,
        test_data,
        test_cols,
    )


@app.callback(
    Output("interaction-store", "data"),
    Output("confirmed-variable-store", "data", allow_duplicate=True),
    Output("interaction-status", "children", allow_duplicate=True),
    Input("confirm-interaction-button", "n_clicks"),
    State("nested-preview-store", "data"),
    State("parent-variable", "value"),
    State("parent-bin", "value"),
    State("child-variable", "value"),
    State("interaction-store", "data"),
    State("confirmed-variable-store", "data"),
    prevent_initial_call=True,
)
def confirm_interaction(_, preview, parent, parent_bin, child, current, confirmed):
    try:
        if not preview:
            raise ValueError("Preview a nested child variable before confirming it.")
        new_rule = preview["rules"][-1]
        if not parent or not parent_bin or not child or preview.get("parent") != parent or new_rule.get("parent_bin") != parent_bin or new_rule.get("child") != child:
            raise ValueError("The nested preview is stale. Choose parent, bin, and child, then preview again.")
        current = current or []
        duplicate = next((item for item in current if item["name"] == preview["name"]), None)
        if duplicate and duplicate.get("parent") != preview.get("parent"):
            raise ValueError(f"Feature name {preview['name']} already exists with a different parent. Choose a different nested feature name.")
        if not duplicate and preview.get("name") == nested_feature_name(preview.get("parent")):
            legacy_items = [item for item in current if is_legacy_parent_child_nested(item, preview.get("parent"))]
            if legacy_items:
                merged_preview = dict(preview)
                merged_rules = []
                merged_map = {}
                for item in legacy_items:
                    merged_rules.extend(item.get("rules", []))
                    merged_map.update(item.get("merge_map", {}))
                merged_rules.append(new_rule)
                deduped_rules = {}
                for rule in merged_rules:
                    deduped_rules[rule["parent_bin"]] = rule
                merged_preview["rules"] = list(deduped_rules.values())
                if merged_map:
                    merged_preview["merge_map"] = merged_map
                children = sorted({rule.get("child") for rule in merged_preview.get("rules", []) if rule.get("child")})
                merged_preview["child"] = children[0] if len(children) == 1 else "multiple child variables"
                legacy_names = {item["name"] for item in legacy_items}
                current = [item for item in current if item["name"] not in legacy_names]
                current.append(merged_preview)
                confirmed = [item for item in (confirmed or []) if item.get("name") not in legacy_names]
                entry = {"type": "interaction", "name": merged_preview["name"]}
                if entry not in confirmed:
                    confirmed.append(entry)
                return current, confirmed, f"Combined existing nested rules into {merged_preview['name']} as one parent-level model variable."
        if duplicate:
            existing_bins = {rule["parent_bin"] for rule in duplicate.get("rules", [])}
            duplicate["parent_config"] = preview["parent_config"]
            duplicate["auto_name"] = preview.get("auto_name", duplicate.get("auto_name"))
            duplicate["depth"] = max(int(duplicate.get("depth", 1)), int(preview.get("depth", 1)))
            if new_rule["parent_bin"] in existing_bins:
                duplicate["rules"] = [new_rule if rule["parent_bin"] == new_rule["parent_bin"] else rule for rule in duplicate["rules"]]
                action = "Updated"
            else:
                duplicate.setdefault("rules", []).append(new_rule)
                action = "Added bin to"
            children = sorted({rule.get("child") for rule in duplicate.get("rules", []) if rule.get("child")})
            duplicate["child"] = children[0] if len(children) == 1 else "multiple child variables"
        else:
            preview["child"] = new_rule.get("child")
            current.append(preview)
            action = "Confirmed"
        confirmed = confirmed or []
        entry = {"type": "interaction", "name": preview["name"]}
        if entry not in confirmed:
            confirmed.append(entry)
        return current, confirmed, f"{action} nested feature {preview['name']} as one combined model variable."
    except Exception as exc:
        return no_update, no_update, f"Confirm nested feature failed: {exc}"


def nested_feature_name(parent):
    return clean_feature_name(f"{parent}_nested")[:90]


def is_legacy_parent_child_nested(item: dict, parent: str | None) -> bool:
    if not parent or item.get("parent") != parent:
        return False
    children = {rule.get("child") for rule in item.get("rules", []) if rule.get("child")}
    if not children and item.get("child"):
        children = {item.get("child")}
    legacy_names = {clean_feature_name(f"{parent}_{child}_nested")[:90] for child in children if child}
    return item.get("name") in legacy_names


def clean_feature_name(value):
    if not value:
        return ""
    cleaned = "".join(char if char.isalnum() or char == "_" else "_" for char in str(value).strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")


def slice_parent_bin(df, parent, config, parent_bin):
    return df.loc[bin_series(df[parent], config).eq(parent_bin), :].copy()


@app.callback(
    Output("interaction-list", "children"),
    Input("interaction-store", "data"),
    Input("confirmed-variable-store", "data"),
)
def render_interactions(interactions, confirmed):
    display_interactions = visible_interactions(interactions, None, confirmed)
    if not display_interactions:
        return html.Div("No nested interactions yet.", className="muted")
    cards = []
    for item in display_interactions:
        steps = lineage_steps(item, interactions)
        children = sorted({rule.get("child") for rule in item.get("rules", []) if rule.get("child")})
        child_text = children[0] if len(children) == 1 else ", ".join(children)
        cards.append(
            html.Div(
                [
                    html.Div(
                        [
                            html.Span(f"L{item.get('depth', 1)}", className="lineage-level"),
                            html.Span(item["name"], className="lineage-name"),
                        ],
                        className="lineage-head",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(step["title"], className=f"lineage-step-title lineage-step-{step['kind']}"),
                                    html.Div(step["body"], className="lineage-step-body"),
                                ],
                                className="lineage-step",
                            )
                            for step in steps
                        ],
                        className="lineage-steps",
                    ),
                    html.Div(
                        [
                            html.Span(f"Parent: {item['parent']}"),
                            html.Span(f"Children: {child_text or item.get('child', '')}"),
                            html.Span(f"Configured parent bins: {len(item.get('rules', []))}"),
                        ],
                        className="lineage-meta",
                    ),
                ],
                className="lineage-card",
            )
        )
    return html.Div(
        [
            html.Div("Nested Feature Lineage", className="table-title"),
            html.Div("Read each card top to bottom: source variable, parent-bin rules, then the nested feature created.", className="muted mb-2"),
            html.Div(cards, className="lineage-list"),
        ]
    )


@app.callback(
    Output("combined-nested-train-chart", "children"),
    Output("combined-nested-test-chart", "children"),
    Output("combined-nested-train-table", "data"),
    Output("combined-nested-train-table", "columns"),
    Output("combined-nested-test-table", "data"),
    Output("combined-nested-test-table", "columns"),
    Input("interaction-store", "data"),
    Input("confirmed-variable-store", "data"),
    State("split-store", "data"),
)
def render_combined_nested(interactions, confirmed, split_payload):
    display_interactions = visible_interactions(interactions, None, confirmed)
    if not display_interactions or not split_payload:
        return empty_chart("Combined Nested Train"), empty_chart("Combined Nested Test"), [], [], [], []
    target = split_payload["target"]
    splits = splitframes_from_payload(split_payload)
    item = display_interactions[-1]
    active_nested = selected_interactions(interactions, None, confirmed)
    combined_splits, combined_configs = materialize_nested_features(splits, target, {}, active_nested)
    train_summary = bin_summary(combined_splits.train, item["name"], target, combined_configs[item["name"]])
    test_summary = bin_summary(combined_splits.test, item["name"], target, combined_configs[item["name"]])
    train_data, train_cols = table_payload(train_summary)
    test_data, test_cols = table_payload(test_summary)
    return (
        simple_bin_chart(train_summary, f"Combined Train: {item['name']}"),
        simple_bin_chart(test_summary, f"Combined Test: {item['name']}"),
        train_data,
        train_cols,
        test_data,
        test_cols,
    )


@app.callback(
    Output("merge-nested-variable", "options"),
    Output("merge-nested-variable", "value"),
    Input("interaction-store", "data"),
    Input("confirmed-variable-store", "data"),
    State("merge-nested-variable", "value"),
)
def refresh_merge_nested_variables(interactions, confirmed, current):
    display_interactions = visible_interactions(interactions, None, confirmed)
    if not display_interactions:
        return [], None
    options = [{"label": item["name"], "value": item["name"]} for item in display_interactions]
    valid = {item["name"] for item in display_interactions}
    value = current if current in valid else display_interactions[-1]["name"]
    return options, value


@app.callback(
    Output("merge-nested-bins", "options"),
    Input("merge-nested-variable", "value"),
    Input("interaction-store", "data"),
    State("split-store", "data"),
)
def refresh_merge_nested_bins(variable, interactions, split_payload):
    if not variable or not interactions or not split_payload:
        return []
    item = next((candidate for candidate in interactions if candidate["name"] == variable), None)
    if not item:
        return []
    target = split_payload["target"]
    splits = splitframes_from_payload(split_payload)
    combined_splits, combined_configs = materialize_nested_features(splits, target, {}, interactions)
    summary = bin_summary(combined_splits.train, item["name"], target, combined_configs[item["name"]])
    return [{"label": row["bin"], "value": row["bin"]} for _, row in summary.iterrows()]


@app.callback(
    Output("interaction-store", "data", allow_duplicate=True),
    Output("merge-nested-status", "children"),
    Input("merge-nested-button", "n_clicks"),
    State("merge-nested-variable", "value"),
    State("merge-nested-bins", "value"),
    State("merge-nested-name", "value"),
    State("interaction-store", "data"),
    prevent_initial_call=True,
)
def apply_nested_bin_merge(_, variable, bins_to_merge, group_name, interactions):
    try:
        if not variable or not bins_to_merge or len(bins_to_merge) < 2:
            raise ValueError("Choose a nested variable and at least two bins to merge.")
        clean_name = clean_feature_name(group_name) or auto_merge_name(variable, bins_to_merge)
        interactions = interactions or []
        item = next((candidate for candidate in interactions if candidate["name"] == variable), None)
        if not item:
            raise ValueError("Nested variable not found.")
        merge_map = dict(item.get("merge_map", {}))
        for bin_label in bins_to_merge:
            merge_map[str(bin_label)] = clean_name
        item["merge_map"] = merge_map
        return interactions, f"Merged {len(bins_to_merge)} bins into {clean_name} for {variable}."
    except Exception as exc:
        return no_update, f"Merge failed: {exc}"


@app.callback(
    Output("unmerge-nested-group", "options"),
    Output("merge-nested-map", "children"),
    Input("merge-nested-variable", "value"),
    Input("interaction-store", "data"),
)
def render_nested_merge_map(variable, interactions):
    if not variable or not interactions:
        return [], html.Div("No merged nested bins yet.", className="muted")
    item = next((candidate for candidate in interactions if candidate["name"] == variable), None)
    if not item or not item.get("merge_map"):
        return [], html.Div("No merged nested bins yet.", className="muted")
    merge_map = item["merge_map"]
    groups = sorted(set(merge_map.values()))
    rows = [{"original_bin": original, "merged_group": group} for original, group in sorted(merge_map.items(), key=lambda pair: (pair[1], pair[0]))]
    table = dash_table.DataTable(
        data=rows,
        columns=[{"name": col, "id": col} for col in ["merged_group", "original_bin"]],
        page_size=8,
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "7px", "textAlign": "left"},
        style_header={"backgroundColor": "#e5e7eb", "fontWeight": "bold"},
    )
    return [{"label": group, "value": group} for group in groups], table


@app.callback(
    Output("interaction-store", "data", allow_duplicate=True),
    Output("merge-nested-status", "children", allow_duplicate=True),
    Input("unmerge-nested-button", "n_clicks"),
    State("merge-nested-variable", "value"),
    State("unmerge-nested-group", "value"),
    State("interaction-store", "data"),
    prevent_initial_call=True,
)
def unmerge_nested_group(_, variable, group, interactions):
    try:
        if not variable or not group:
            raise ValueError("Choose a nested variable and merged group to unmerge.")
        item = next((candidate for candidate in (interactions or []) if candidate["name"] == variable), None)
        if not item or not item.get("merge_map"):
            raise ValueError("No merge map found for this nested variable.")
        before = len(item["merge_map"])
        item["merge_map"] = {original: merged for original, merged in item["merge_map"].items() if merged != group}
        removed = before - len(item["merge_map"])
        if not item["merge_map"]:
            item.pop("merge_map", None)
        return interactions, f"Unmerged {removed} bins from {group}."
    except Exception as exc:
        return no_update, f"Unmerge failed: {exc}"


@app.callback(
    Output("confirmed-variable-list", "children"),
    Input("confirmed-variable-store", "data"),
)
def render_confirmed_variables(confirmed):
    if not confirmed:
        return html.Div("No variables confirmed for modeling yet.", className="muted")
    rows = [{"type": "single model variable" if item["type"] == "interaction" else "base variable", "variable": item["name"]} for item in confirmed]
    return dash_table.DataTable(
        data=rows,
        columns=[{"name": col, "id": col} for col in ["type", "variable"]],
        style_cell={"fontSize": 12, "padding": "6px", "textAlign": "left"},
        style_header={"backgroundColor": "#e5e7eb", "fontWeight": "bold"},
    )


@app.callback(
    Output("binning-model-variable-dropdown", "options"),
    Output("binning-model-variable-dropdown", "value"),
    Input("confirmed-variable-store", "data"),
)
def refresh_binning_workspace_selector(confirmed):
    confirmed = confirmed or []
    options = [{"label": item["name"], "value": item["name"]} for item in confirmed]
    all_names = [item["name"] for item in confirmed]
    return options, all_names


@app.callback(
    Output("confirmed-variable-store", "data", allow_duplicate=True),
    Output("interaction-store", "data", allow_duplicate=True),
    Output("binning-reset-status", "children", allow_duplicate=True),
    Input("binning-model-variable-dropdown", "value"),
    State("confirmed-variable-store", "data"),
    State("interaction-store", "data"),
    prevent_initial_call=True,
)
def remove_workspace_variables(selected_names, confirmed, interactions):
    if selected_names is None or confirmed is None:
        return no_update, no_update, no_update
    selected = set(selected_names)
    current_names = {item["name"] for item in confirmed}
    if selected == current_names:
        return no_update, no_update, no_update
    updated_confirmed = [item for item in confirmed if item["name"] in selected]
    kept_interaction_names = {item["name"] for item in updated_confirmed if item.get("type") == "interaction"}
    updated_interactions = selected_interactions(interactions or [], kept_interaction_names)
    removed = sorted(current_names - selected)
    return updated_confirmed, updated_interactions, f"Removed from confirmed workspace: {', '.join(removed)}."


@app.callback(
    Output("model-variable-dropdown", "options"),
    Output("model-variable-dropdown", "value"),
    Input("confirmed-variable-store", "data"),
    Input("model-variable-dropdown", "value"),
)
def refresh_model_variable_selector(confirmed, modeling_value):
    confirmed = confirmed or []
    options = [{"label": item["name"], "value": item["name"]} for item in confirmed]
    valid = {item["name"] for item in confirmed}
    all_names = [item["name"] for item in confirmed]
    trigger = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else "confirmed-variable-store"
    if trigger == "model-variable-dropdown":
        value = [name for name in (modeling_value or []) if name in valid]
    else:
        value = [name for name in (modeling_value or all_names) if name in valid]
    return options, value


@app.callback(
    Output("binning-export-status", "children"),
    Input("binning-export-button", "n_clicks"),
    State("binning-export-format", "value"),
    State("split-store", "data"),
    State("bin-config-store", "data"),
    State("interaction-store", "data"),
    State("confirmed-variable-store", "data"),
    State("binning-model-variable-dropdown", "value"),
    prevent_initial_call=True,
)
def export_binning_data(_, export_format, split_payload, configs, interactions, confirmed, selected_variables):
    try:
        frames, combined = build_binning_export(split_payload, configs, interactions, confirmed, selected_variables)
        if export_format == "xlsx":
            path = unique_output_path(OUTPUT_DIR / "binned_variables_export.xlsx")
            with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
                for dataset, frame in frames.items():
                    frame.to_excel(writer, index=False, sheet_name=dataset)
                combined.to_excel(writer, index=False, sheet_name="Combined")
        elif export_format == "parquet":
            path = unique_output_path(OUTPUT_DIR / "binned_variables_export.parquet")
            combined.to_parquet(path, index=False)
        elif export_format == "csv":
            path = unique_output_path(OUTPUT_DIR / "binned_variables_export.csv")
            combined.to_csv(path, index=False)
        else:
            raise ValueError("Choose Excel, Parquet, or CSV.")
        engineered = [col for col in combined.columns if col.endswith("_bin") or any(col == item.get("name") for item in (interactions or []))]
        return f"Exported {len(combined):,} rows with {len(engineered)} engineered columns to {path.resolve()}."
    except Exception as exc:
        return f"Export failed: {exc}"


@app.callback(
    Output("model-store", "data"),
    Output("scorecard-store", "data"),
    Output("score-data-store", "data"),
    Output("model-status", "children"),
    Output("coeff-table", "data"),
    Output("coeff-table", "columns"),
    Output("vif-table", "data"),
    Output("vif-table", "columns"),
    Output("vif-table", "style_data_conditional"),
    Output("metrics-table", "data"),
    Output("metrics-table", "columns"),
    Output("scorecard-table", "data"),
    Output("scorecard-table", "columns"),
    Input("fit-button", "n_clicks"),
    State("split-store", "data"),
    State("bin-config-store", "data"),
    State("interaction-store", "data"),
    State("confirmed-variable-store", "data"),
    State("model-variable-dropdown", "value"),
    State("base-score", "value"),
    State("base-odds", "value"),
    State("pdo", "value"),
    State("points-offset", "value"),
    prevent_initial_call=True,
)
def fit_scorecard(_, split_payload, configs, interactions, confirmed, selected_variables, base_score, base_odds, pdo, points_offset):
    try:
        if not split_payload or not configs:
            raise ValueError("Create splits and bin variables first.")
        confirmed = confirmed or []
        selected_variables = set(selected_variables or [])
        if not confirmed:
            raise ValueError("Confirm at least one base or nested variable before modeling.")
        if not selected_variables:
            raise ValueError("Select at least one confirmed variable for modeling.")
        target = split_payload["target"]
        splits = splitframes_from_payload(split_payload)
        base_names = [item["name"] for item in confirmed if item["type"] == "base" and item["name"] in selected_variables]
        interaction_names = {item["name"] for item in confirmed if item["type"] == "interaction" and item["name"] in selected_variables}
        missing_base = [name for name in base_names if name not in configs]
        if missing_base:
            raise ValueError(f"Confirmed variables are no longer binned: {', '.join(missing_base)}")
        selected_configs = {name: configs[name] for name in base_names}
        if not selected_configs and not interaction_names:
            raise ValueError("No confirmed variables are available for modeling.")
        all_interaction_splits, all_interaction_configs = materialize_nested_features(splits, target, {}, interactions or [])
        model_splits = all_interaction_splits
        model_configs = dict(selected_configs)
        for name in interaction_names:
            if name not in all_interaction_configs:
                raise ValueError(f"Nested variable dependency is missing: {name}")
            model_configs[name] = all_interaction_configs[name]
        result = fit_model(model_splits, target, model_configs)
        raw_scorecard = scorecard_points(result, model_splits.train, target, model_configs, float(base_score), float(base_odds), float(pdo))
        scorecard = apply_points_offset(raw_scorecard, float(points_offset or 0), result["active_variables"])
        scorecard = scorecard_with_bin_details(scorecard, interactions or [], model_configs)
        include_validation = has_validation(split_payload)
        score_payload = {
            label: dataframe_to_json(calculate_scores(result, frame, model_splits.train, target, model_configs, float(base_score), float(base_odds), float(pdo)))
            for label, frame in split_dataset_items(model_splits, include_validation)
        }

        coefficients = result["coefficients"].round(6)
        vif = result["vif"].round(3)
        metrics = result["metrics"].round(4)
        scorecard_display = scorecard.round(6)
        train_auc = float(metrics.loc[metrics["dataset"].eq("Train"), "auc"].iloc[0])
        alert = ""
        if include_validation and metrics["dataset"].eq("Validation").any():
            validation_auc = float(metrics.loc[metrics["dataset"].eq("Validation"), "auc"].iloc[0])
            alert = " Overfitting alert: Validation AUC is more than 0.05 below Train AUC." if train_auc - validation_auc > 0.05 else ""
        model_payload = {
            "coefficients": coefficients.to_json(orient="split"),
            "vif": vif.to_json(orient="split"),
            "metrics": metrics.to_json(orient="split"),
            "configs": model_configs,
            "selected_variables": sorted(selected_variables),
            "has_validation": include_validation,
        }
        return (
            model_payload,
            scorecard.to_json(orient="split"),
            score_payload,
            f"Model fitted with {len(result['active_variables'])} variables.{alert}",
            coefficients.to_dict("records"),
            [{"name": col, "id": col} for col in coefficients.columns],
            vif.to_dict("records"),
            [{"name": col, "id": col} for col in vif.columns],
            [{"if": {"filter_query": "{vif} > 5", "column_id": "vif"}, "backgroundColor": "#fee2e2", "color": "#991b1b", "fontWeight": "bold"}],
            metrics.to_dict("records"),
            [{"name": col, "id": col} for col in metrics.columns],
            scorecard_display.to_dict("records"),
            [{"name": col, "id": col} for col in scorecard_display.columns],
        )
    except Exception as exc:
        return no_update, no_update, no_update, f"Model fit failed: {exc}", no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update, no_update


@app.callback(
    Output("score-bin-train-chart", "children"),
    Output("score-bin-test-chart", "children"),
    Output("score-bin-validation-chart", "children"),
    Output("score-bin-train-table", "data"),
    Output("score-bin-train-table", "columns"),
    Output("score-bin-test-table", "data"),
    Output("score-bin-test-table", "columns"),
    Output("score-bin-validation-table", "data"),
    Output("score-bin-validation-table", "columns"),
    Output("score-bin-status", "children"),
    Output("score-cutoff-1", "value"),
    Output("score-cutoff-2", "value"),
    Output("score-cutoff-3", "value"),
    Output("score-cutoff-4", "value"),
    Output("score-bin-train-chart-col", "md"),
    Output("score-bin-test-chart-col", "md"),
    Output("score-bin-validation-chart-col", "style"),
    Output("score-bin-train-table-col", "md"),
    Output("score-bin-test-table-col", "md"),
    Output("score-bin-validation-table-col", "style"),
    Input("score-data-store", "data"),
    Input("score-bin-button", "n_clicks"),
    State("score-bin-count", "value"),
    State("score-bin-breaks", "value"),
)
def render_score_bins(scores_payload, _, bin_count, manual_breaks):
    if not scores_payload:
        empty = empty_chart("Score Bins")
        return empty, empty, empty, [], [], [], [], [], [], "Fit a model to create score bins.", no_update, no_update, no_update, no_update, 6, 6, {"display": "none"}, 6, 6, {"display": "none"}
    train = dataframe_from_json(scores_payload["Train"])
    breaks = parse_score_breaks(manual_breaks)
    if breaks:
        edges = [-float("inf")] + breaks + [float("inf")]
        status = f"Using manual score breakpoints from Train: {format_score_break_list(breaks)}."
    else:
        edges = auto_score_edges(train["score"], int(bin_count or 5))
        status = f"Using {len(edges) - 1} quantile score bins learned from Train."
    score_group_cutoffs = edges[1:-1]
    if len(score_group_cutoffs) == 4:
        status = f"{status} Score group cutoffs were updated to match these exact breaks."
        cutoff_outputs = score_group_cutoffs
    else:
        status = f"{status} Score groups need exactly 5 bins, so their cutoffs were left unchanged."
        cutoff_outputs = [no_update, no_update, no_update, no_update]
    outputs = []
    table_outputs = []
    include_validation = "Validation" in scores_payload
    datasets = ["Train", "Test"] + (["Validation"] if include_validation else [])
    summaries_by_dataset = {}
    for dataset in datasets:
        scored = dataframe_from_json(scores_payload[dataset])
        summary = score_bin_summary(scored, edges)
        summaries_by_dataset[dataset] = summary
        outputs.append(simple_bin_chart(summary, f"{dataset} Score Bins"))
        data, cols = table_payload(summary)
        table_outputs.extend([data, cols])
    if not include_validation:
        outputs.append(empty_chart("Validation Score Bins"))
        table_outputs.extend([[], []])
    validation_style = {} if include_validation else {"display": "none"}
    column_width = 4 if include_validation else 6
    return outputs[0], outputs[1], outputs[2], *table_outputs, status, *cutoff_outputs, column_width, column_width, validation_style, column_width, column_width, validation_style


@app.callback(
    Output("score-band-table", "data"),
    Output("score-band-table", "columns"),
    Output("score-band-status", "children"),
    Input("score-data-store", "data"),
    Input("score-cutoff-1", "value"),
    Input("score-cutoff-2", "value"),
    Input("score-cutoff-3", "value"),
    Input("score-cutoff-4", "value"),
)
def render_score_bands(scores_payload, c1, c2, c3, c4):
    if not scores_payload:
        return [], [], "Fit a model to calculate score groups."
    cutoffs = [c1, c2, c3, c4]
    if any(value is None for value in cutoffs) or sorted(cutoffs) != list(cutoffs):
        return [], [], "Score cutoffs must be filled and increasing."
    rows, columns = score_band_table(scores_payload, cutoffs)
    return rows, columns, "Score groups: Deep Subprime, Subprime, Near Prime, Prime, Super Prime."


@app.callback(
    Output("variable-review-page", "children"),
    Output("variable-review-status", "children"),
    Input("split-store", "data"),
    Input("bin-config-store", "data"),
    Input("interaction-store", "data"),
    Input("confirmed-variable-store", "data"),
)
def render_variable_review(split_payload, configs, interactions, confirmed):
    count = len(confirmed or [])
    return review_variable_sections(split_payload, configs, interactions, confirmed), f"Reviewing {count} confirmed model variable{'s' if count != 1 else ''}."


@app.callback(
    Output("psi-csi-datasets-store", "data"),
    Output("psi-csi-upload-status", "children"),
    Input("psi-csi-upload", "contents"),
    State("psi-csi-upload", "filename"),
    State("psi-csi-datasets-store", "data"),
    prevent_initial_call=True,
)
def upload_psi_csi_datasets(contents, filenames, existing):
    try:
        if not contents:
            raise ValueError("Choose one or more monitoring datasets.")
        existing = existing or {}
        if not isinstance(contents, list):
            contents = [contents]
            filenames = [filenames]
        messages = []
        for content, filename in zip(contents, filenames):
            df = parse_upload(content, filename)
            existing[filename] = dataframe_to_json(df)
            messages.append(f"{filename}: {len(df):,} rows")
        return existing, "Loaded monitoring datasets: " + "; ".join(messages)
    except Exception as exc:
        return no_update, f"Monitoring upload failed: {exc}"


@app.callback(
    Output("psi-table", "data"),
    Output("psi-table", "columns"),
    Output("csi-table", "data"),
    Output("csi-table", "columns"),
    Input("score-data-store", "data"),
    Input("split-store", "data"),
    Input("interaction-store", "data"),
    Input("model-store", "data"),
    Input("scorecard-store", "data"),
    Input("psi-csi-datasets-store", "data"),
)
def render_psi_csi(scores_payload, split_payload, interactions, model_payload, scorecard_payload, monitoring_payloads):
    if not scores_payload or not split_payload or not model_payload or not scorecard_payload:
        empty_cols = []
        return [], empty_cols, [], empty_cols
    scorecard = dataframe_from_json(scorecard_payload)
    configs = model_payload.get("configs") or {}
    selected = model_payload.get("selected_variables") or list(configs.keys())
    train_scores = dataframe_from_json(scores_payload["Train"])["score"]
    score_edges = auto_score_edges(train_scores, 10)
    expected_score_counts = pd.cut(train_scores, bins=score_edges, include_lowest=True).value_counts().sort_index()
    psi_rows = []
    for dataset, payload in scores_payload.items():
        if dataset == "Train":
            continue
        scored = dataframe_from_json(payload)
        actual_counts = pd.cut(scored["score"], bins=score_edges, include_lowest=True).value_counts().sort_index()
        psi_rows.append({"dataset": dataset, "type": "Current split", "psi": round(stability_index(expected_score_counts, actual_counts), 6), "rows": int(len(scored))})

    target = split_payload["target"]
    splits = splitframes_from_payload(split_payload)
    active_nested = selected_interactions(interactions, selected)
    materialized_splits, materialized_configs = materialize_nested_features(splits, target, {}, active_nested)
    merged_configs = dict(materialized_configs)
    merged_configs.update(configs)

    csi_rows = []
    train_frame = materialized_splits.train
    comparison_frames = {label: frame for label, frame in split_dataset_items(materialized_splits, has_validation(split_payload)) if label != "Train"}
    monitoring_payloads = monitoring_payloads or {}
    for name, payload in monitoring_payloads.items():
        raw = dataframe_from_json(payload)
        if raw is None or raw.empty:
            continue
        monitor_frame, _ = materialize_monitoring_frame(raw, split_payload, interactions, selected)
        comparison_frames[f"Uploaded: {name}"] = monitor_frame
        monitor_scores = score_rows_with_scorecard(monitor_frame, merged_configs, selected, scorecard)
        actual_counts = pd.cut(monitor_scores, bins=score_edges, include_lowest=True).value_counts().sort_index()
        psi_rows.append({"dataset": name, "type": "Uploaded dataset", "psi": round(stability_index(expected_score_counts, actual_counts), 6), "rows": int(len(raw))})

    for variable in selected:
        if variable not in train_frame.columns or variable not in merged_configs:
            continue
        expected_counts = bin_series(train_frame[variable], merged_configs[variable]).value_counts()
        for dataset, frame in comparison_frames.items():
            if variable not in frame.columns:
                continue
            actual_counts = bin_series(frame[variable], merged_configs[variable]).value_counts()
            csi_rows.append({"variable": variable, "dataset": dataset, "csi": round(stability_index(expected_counts, actual_counts), 6), "rows": int(len(frame))})

    psi_cols = [{"name": col, "id": col} for col in ["dataset", "type", "psi", "rows"]]
    csi_cols = [{"name": col, "id": col} for col in ["variable", "dataset", "csi", "rows"]]
    return psi_rows, psi_cols, csi_rows, csi_cols


@app.callback(
    Output("report-page", "children"),
    Input("model-store", "data"),
    Input("scorecard-store", "data"),
    Input("score-data-store", "data"),
    Input("score-band-table", "data"),
    Input("split-store", "data"),
    Input("interaction-store", "data"),
)
def render_report_page(model_payload, scorecard_payload, scores_payload, score_band_rows, split_payload, interactions):
    if not model_payload or not scorecard_payload:
        return html.Div("Fit a model to populate the report.", className="muted")
    coefficients = dataframe_from_json(model_payload["coefficients"])
    vif = dataframe_from_json(model_payload["vif"])
    metrics = dataframe_from_json(model_payload["metrics"])
    scorecard = dataframe_from_json(scorecard_payload)
    band_df = pd.DataFrame(score_band_rows or [])
    scorecard_data, scorecard_cols = table_payload(scorecard)
    coeff_data, coeff_cols = table_payload(coefficients)
    vif_data, vif_cols = table_payload(vif)
    metrics_data, metrics_cols = table_payload(metrics)
    band_data, band_cols = table_payload(band_df) if not band_df.empty else ([], [])
    return html.Div(
        [
            section_title("Model Report"),
            html.Div("Performance", className="report-section-label"),
            metric_chart(metrics),
            roc_curve_chart(scores_payload, metrics),
            result_table_static("Report Performance", metrics_data, metrics_cols),
            html.Div("Selected Variable Binning", className="report-section-label"),
            report_variable_sections(split_payload, interactions, model_payload),
            html.Div("Score Distribution", className="report-section-label"),
            combined_score_distribution_chart(scores_payload),
            result_table_static("Report Scorecard", scorecard_data, scorecard_cols),
            result_table_static("Report Coefficients", coeff_data, coeff_cols),
            result_table_static("Report VIF", vif_data, vif_cols),
            result_table_static("Report Score Groups", band_data, band_cols),
        ]
    )


def report_variable_bin_dataframe(split_payload, interactions, model_payload):
    if not split_payload or not model_payload:
        return pd.DataFrame()
    configs = model_payload.get("configs") or {}
    selected = model_payload.get("selected_variables") or list(configs.keys())
    target = split_payload["target"]
    splits = splitframes_from_payload(split_payload)
    active_nested = selected_interactions(interactions, selected)
    materialized_splits, materialized_configs = materialize_nested_features(splits, target, {}, active_nested)
    merged_configs = dict(materialized_configs)
    merged_configs.update(configs)
    rows = []
    for variable in selected:
        if variable not in merged_configs:
            continue
        for dataset, frame in split_dataset_items(materialized_splits, has_validation(split_payload)):
            if variable not in frame.columns:
                continue
            summary = bin_summary(frame, variable, target, merged_configs[variable]).copy()
            summary.insert(0, "dataset", dataset)
            summary.insert(1, "variable", variable)
            rows.append(summary)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def write_comprehensive_html_report(path: Path, scorecard: pd.DataFrame, coefficients: pd.DataFrame, vif: pd.DataFrame, metrics: pd.DataFrame, bands: pd.DataFrame, split_payload, interactions, model_payload, scores_payload) -> tuple[Path, str]:
    variable_sections = []
    configs = model_payload.get("configs") or {}
    selected = model_payload.get("selected_variables") or list(configs.keys())
    if split_payload:
        target = split_payload["target"]
        splits = splitframes_from_payload(split_payload)
        active_nested = selected_interactions(interactions, selected)
        materialized_splits, materialized_configs = materialize_nested_features(splits, target, {}, active_nested)
        merged_configs = dict(materialized_configs)
        merged_configs.update(configs)
        for variable in selected:
            if variable not in merged_configs:
                continue
            chart_imgs = []
            for dataset, frame in split_dataset_items(materialized_splits, has_validation(split_payload)):
                if variable not in frame.columns:
                    continue
                summary = bin_summary(frame, variable, target, merged_configs[variable])
                image = variable_binning_image(summary, f"{dataset}: {variable}")
                if image:
                    chart_imgs.append(f'<img src="{image}" alt="{dataset} {variable} binning chart">')
            if chart_imgs:
                variable_sections.append(f"<section><h2>{variable}</h2><div class='chart-grid'>{''.join(chart_imgs)}</div></section>")
    roc_image = roc_curve_image(scores_payload, metrics)
    dist_image = score_distribution_image(scores_payload)
    css = """
    <style>
    body{font-family:Arial,sans-serif;color:#17202a;margin:34px;background:#f6f8fb}
    h1{font-size:28px;margin:0 0 4px;color:#0f172a} h2{font-size:19px;margin:26px 0 12px;color:#0f172a}
    .subtitle{color:#64748b;margin-bottom:22px}.panel,section{background:white;border:1px solid #dbe2ea;border-radius:10px;padding:18px;margin:16px 0}
    .chart-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.chart-grid img,.wide-chart{width:100%;height:auto;display:block}
    table{border-collapse:collapse;width:100%;margin:10px 0 20px;background:white} th{background:#1f2937;color:white;text-align:left}
    td,th{border:1px solid #ccd4dc;padding:7px;font-size:12px}.two-col{display:grid;grid-template-columns:1fr 1fr;gap:16px}
    @media(max-width:1100px){.chart-grid,.two-col{grid-template-columns:1fr}}
    </style>
    """
    html_doc = f"""
    <html><head><meta charset="utf-8">{css}</head><body>
    <h1>Credit Scorecard Development Report</h1>
    <div class="subtitle">Generated {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}</div>
    <section><h2>Model Performance</h2><div class="two-col">
    {f'<img class="wide-chart" src="{roc_image}" alt="ROC AUC chart">' if roc_image else ''}
    {metrics.to_html(index=False, float_format=lambda x: f"{x:.4f}")}
    </div></section>
    <section><h2>Score Distribution</h2>{f'<img class="wide-chart" src="{dist_image}" alt="Score distribution chart">' if dist_image else ''}</section>
    <section><h2>Scorecard</h2>{scorecard.to_html(index=False, float_format=lambda x: f"{x:.6f}")}</section>
    <section><h2>Coefficients</h2>{coefficients.to_html(index=False, float_format=lambda x: f"{x:.6f}")}</section>
    <section><h2>VIF Audit</h2>{vif.to_html(index=False, float_format=lambda x: f"{x:.3f}")}</section>
    {f"<section><h2>Score Groups</h2>{bands.to_html(index=False, float_format=lambda x: f'{x:.6f}')}</section>" if bands is not None and not bands.empty else ""}
    <h2>Selected Variable Binning Charts</h2>
    {''.join(variable_sections)}
    </body></html>
    """
    path.write_text(html_doc, encoding="utf-8")
    return path, "HTML report generated with embedded charts. PDF generation requires WeasyPrint native dependencies to be installed separately on Windows"


def result_table_static(title: str, data, columns):
    return html.Div(
        [
            html.H3(title, className="table-title"),
            dash_table.DataTable(
                data=data,
                columns=columns,
                page_size=10,
                style_table={"overflowX": "auto"},
                style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "7px", "textAlign": "left"},
                style_header={"backgroundColor": "#1f2937", "color": "white", "fontWeight": "bold"},
            ),
        ],
        className="panel table-panel",
    )


@app.callback(
    Output("export-status", "children"),
    Input("excel-button", "n_clicks"),
    Input("report-button", "n_clicks"),
    Input("scored-export-button", "n_clicks"),
    State("scorecard-store", "data"),
    State("model-store", "data"),
    State("score-band-table", "data"),
    State("split-store", "data"),
    State("interaction-store", "data"),
    State("score-data-store", "data"),
    State("scored-export-format", "value"),
    State("score-cutoff-1", "value"),
    State("score-cutoff-2", "value"),
    State("score-cutoff-3", "value"),
    State("score-cutoff-4", "value"),
    prevent_initial_call=True,
)
def export_outputs(excel_clicks, report_clicks, scored_clicks, scorecard_payload, model_payload, score_band_rows, split_payload, interactions, scores_payload, scored_format, c1, c2, c3, c4):
    try:
        if not scorecard_payload or not model_payload:
            raise ValueError("Fit a model first.")
        scorecard = dataframe_from_json(scorecard_payload)
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]
        if trigger == "scored-export-button":
            cutoffs = [c1, c2, c3, c4]
            frames, combined = build_scored_dataset_export(split_payload, interactions, model_payload, scorecard_payload, scores_payload, cutoffs)
            if scored_format == "xlsx":
                path = unique_output_path(OUTPUT_DIR / "scored_dataset_export.xlsx")
                with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
                    for dataset, frame in frames.items():
                        frame.to_excel(writer, index=False, sheet_name=dataset)
                    combined.to_excel(writer, index=False, sheet_name="Combined")
            elif scored_format == "csv":
                path = unique_output_path(OUTPUT_DIR / "scored_dataset_export.csv")
                combined.to_csv(path, index=False)
            elif scored_format == "parquet":
                path = unique_output_path(OUTPUT_DIR / "scored_dataset_export.parquet")
                combined.to_parquet(path, index=False)
            else:
                raise ValueError("Choose Excel, CSV, or Parquet.")
            return f"Scored dataset exported to {path.resolve()} with {len(combined):,} rows."

        if trigger == "excel-button":
            path = unique_output_path(OUTPUT_DIR / "scorecard_report_export.xlsx")
            coefficients = dataframe_from_json(model_payload["coefficients"])
            vif = dataframe_from_json(model_payload["vif"])
            metrics = dataframe_from_json(model_payload["metrics"])
            bands = pd.DataFrame(score_band_rows or [])
            variable_bins = report_variable_bin_dataframe(split_payload, interactions, model_payload)
            with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
                workbook = writer.book
                scorecard.to_excel(writer, index=False, sheet_name="Scorecard")
                coefficients.to_excel(writer, index=False, sheet_name="Coefficients")
                vif.to_excel(writer, index=False, sheet_name="VIF")
                metrics.to_excel(writer, index=False, sheet_name="Performance")
                if not bands.empty:
                    bands.to_excel(writer, index=False, sheet_name="Score Groups")
                if not variable_bins.empty:
                    variable_bins.to_excel(writer, index=False, sheet_name="Variable Binning")
                chart_sheet = workbook.add_worksheet("Charts")
                row_anchor = 1
                for title, image in [
                    ("ROC / AUC", roc_curve_image(scores_payload, metrics)),
                    ("Score Distribution", score_distribution_image(scores_payload)),
                ]:
                    if image:
                        chart_sheet.write(row_anchor, 0, title, workbook.add_format({"bold": True, "font_size": 14}))
                        chart_sheet.insert_image(row_anchor + 1, 0, f"{clean_feature_name(title)}.png", {"image_data": data_uri_to_image_stream(image), "x_scale": 0.75, "y_scale": 0.75})
                        row_anchor += 34
                if split_payload:
                    target = split_payload["target"]
                    splits = splitframes_from_payload(split_payload)
                    selected = model_payload.get("selected_variables") or list((model_payload.get("configs") or {}).keys())
                    active_nested = selected_interactions(interactions, selected)
                    materialized_splits, materialized_configs = materialize_nested_features(splits, target, {}, active_nested)
                    merged_configs = dict(materialized_configs)
                    merged_configs.update(model_payload.get("configs") or {})
                    for variable in selected:
                        if variable not in merged_configs:
                            continue
                        chart_sheet.write(row_anchor, 0, variable, workbook.add_format({"bold": True, "font_size": 14}))
                        col_anchor = 0
                        for dataset, frame in split_dataset_items(materialized_splits, has_validation(split_payload)):
                            if variable not in frame.columns:
                                continue
                            summary = bin_summary(frame, variable, target, merged_configs[variable])
                            image = variable_binning_image(summary, f"{dataset}: {variable}")
                            if image:
                                chart_sheet.insert_image(row_anchor + 1, col_anchor, f"{clean_feature_name(dataset + '_' + variable)}.png", {"image_data": data_uri_to_image_stream(image), "x_scale": 0.45, "y_scale": 0.45})
                                col_anchor += 8
                        row_anchor += 28
            return f"Excel report exported to {path.resolve()}."

        coefficients = dataframe_from_json(model_payload["coefficients"])
        vif = dataframe_from_json(model_payload["vif"])
        metrics = dataframe_from_json(model_payload["metrics"])
        bands = pd.DataFrame(score_band_rows or [])
        path, message = write_comprehensive_html_report(
            unique_output_path(OUTPUT_DIR / "scorecard_report.html"),
            scorecard,
            coefficients,
            vif,
            metrics,
            bands,
            split_payload,
            interactions,
            model_payload,
            scores_payload,
        )
        return f"{message}: {path.resolve()}."
    except Exception as exc:
        return f"Export failed: {exc}"


app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>Credit Scorecard Platform</title>
        {%favicon%}
        {%css%}
        <style>
            body { background:#f5f7fb; color:#17202a; }
            .header { padding:26px 10px 14px; }
            .app-title { font-size:30px; margin:0; font-weight:700; }
            .subtitle { color:#5f6b7a; margin-top:6px; }
            .main-tabs { margin:0 0 16px; border-bottom:1px solid #dbe2ea; }
            .app-tab { padding:12px 18px !important; border:1px solid #dbe2ea !important; border-bottom:0 !important; background:#eef2f7 !important; color:#334155 !important; font-weight:700; }
            .app-tab-selected { padding:12px 18px !important; border:1px solid #dbe2ea !important; border-bottom:1px solid white !important; background:white !important; color:#0f172a !important; font-weight:800; }
            .tab-body { padding-top:12px; }
            .panel { background:white; border:1px solid #dbe2ea; border-radius:10px; padding:18px; margin-bottom:16px; box-shadow:0 8px 24px rgba(15,23,42,.045); }
            .section-title { font-size:17px; font-weight:800; margin:0; color:#0f172a; }
            .step-title { display:flex; align-items:flex-start; gap:10px; padding-bottom:14px; margin-bottom:14px; border-bottom:1px solid #eef2f7; }
            .step-number { display:inline-flex; width:28px; height:28px; align-items:center; justify-content:center; border-radius:999px; background:#1f4054; color:white; font-weight:800; font-size:13px; flex:0 0 28px; }
            .step-title-copy { min-width:0; }
            .section-help { margin-top:3px; color:#64748b; font-size:13px; line-height:1.35; }
            .control-group { margin-top:16px; padding:14px; border:1px solid #e5eaf2; border-radius:10px; background:#fbfdff; }
            .control-group-head { display:flex; align-items:baseline; justify-content:space-between; gap:12px; margin-bottom:10px; }
            .control-group-title { font-size:14px; font-weight:800; color:#1f2937; }
            .control-group-help { color:#64748b; font-size:12px; }
            .table-title { font-size:15px; font-weight:700; margin-bottom:10px; }
            .upload-box { border:2px dashed #9aa8b7; border-radius:10px; padding:26px; text-align:center; background:#fbfcfe; cursor:pointer; transition:border-color .15s ease, background .15s ease; }
            .upload-box:hover { border-color:#1f4054; background:#f8fafc; }
            .mini-upload { padding:18px; }
            .status-line { margin-top:10px; color:#334155; font-size:13px; min-height:20px; }
            .control-row { row-gap:12px; align-items:end; margin-top:2px; }
            label, .form-label { font-size:13px; font-weight:700; color:#334155; margin-bottom:6px; }
            .Select-control, input.form-control, textarea.form-control { border-radius:8px !important; border-color:#cfd8e3 !important; }
            .compact-radio label { margin-right:14px; font-size:13px; color:#334155; }
            .compact-radio input { margin-right:5px; }
            .nested-workspace-summary { min-height:54px; border:1px solid #dbe2ea; border-radius:8px; background:#f8fafc; padding:9px 11px; font-size:13px; color:#334155; }
            .audit-summary-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:10px; margin:8px 0 14px; }
            .audit-summary-card { border:1px solid #dbe2ea; border-radius:10px; background:#f8fafc; padding:12px; display:flex; flex-direction:column; gap:4px; min-height:92px; }
            .audit-summary-card div { color:#64748b; font-size:12px; font-weight:800; text-transform:uppercase; letter-spacing:.02em; }
            .audit-summary-card strong { color:#0f172a; font-size:15px; overflow-wrap:anywhere; }
            .audit-summary-card small { color:#64748b; font-size:12px; line-height:1.3; overflow-wrap:anywhere; }
            .audit-section { margin-top:14px; }
            .wide-button { width:100%; margin-top:24px; border-radius:8px; font-weight:700; }
            .bin-action { width:100%; margin-top:8px; }
            .bin-action:first-child { margin-top:24px; }
            .inline-status { margin-top:0; display:flex; align-items:center; min-height:38px; }
            .slider-block { padding:6px 4px 12px; }
            .chart-row { background:white; border:1px solid #dbe2ea; border-radius:8px; padding:14px 12px 10px; margin:0 0 14px; }
            .inner-chart-row { margin-top:14px; }
            .muted { color:#6b7280; font-size:13px; }
            .small-table { margin-top:10px; }
            .simple-chart { background:#fff; min-height:360px; padding:14px 12px 10px; overflow:hidden; }
            .simple-chart-head { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; margin-bottom:8px; }
            .simple-chart-title { font-size:18px; font-weight:700; line-height:1.2; color:#111827; }
            .iv-pill { background:#eef2f7; color:#1f2937; border:1px solid #d9e1ea; border-radius:999px; padding:4px 10px; font-size:12px; white-space:nowrap; }
            .simple-legend { display:flex; gap:18px; align-items:center; font-size:13px; color:#374151; margin-bottom:8px; }
            .legend-dot { display:inline-block; width:11px; height:11px; border-radius:2px; margin-right:6px; vertical-align:-1px; }
            .legend-line { display:inline-block; width:22px; height:0; border-top:3px solid #1f4054; margin-right:6px; vertical-align:middle; }
            .train-line { border-color:#1f4054; }
            .test-line { border-color:#0ea5a3; }
            .validation-line { border-color:#ef3d4d; }
            .goods-dot, .bar-goods { background:#14a38b; }
            .bads-dot, .bar-bads { background:#e85d4f; }
            .axis-chart { display:grid; grid-template-columns:48px minmax(0, 1fr) 48px; gap:8px; align-items:start; }
            .plot-scroll { overflow-x:auto; overflow-y:auto; padding-bottom:4px; max-height:390px; }
            .plot-layer { position:relative; border-left:1px solid #cfd8e3; border-bottom:1px solid #cfd8e3; background:repeating-linear-gradient(to top, #fff 0, #fff 56px, #eef2f7 57px); overflow:visible; }
            .simple-bars { position:absolute; inset:0; display:flex; align-items:flex-end; gap:10px; padding:0 0 0 0; }
            .bin-column { display:flex; flex-direction:column; align-items:center; justify-content:flex-end; }
            .bin-count { font-size:12px; font-weight:700; color:#111827; margin-bottom:5px; min-height:16px; background:rgba(255,255,255,.86); padding:0 2px; border-radius:3px; }
            .stacked-bar { width:44px; display:flex; flex-direction:column; justify-content:flex-end; border:1px solid #d5dde7; border-radius:4px 4px 0 0; overflow:hidden; background:#f8fafc; }
            .bar-bads { width:100%; flex-shrink:0; }
            .bar-goods { width:100%; flex-shrink:0; }
            .rate-line-layer { position:absolute; inset:0; pointer-events:none; }
            .bad-rate-segment { position:absolute; height:3px; background:#1f4054; transform-origin:0 50%; border-radius:999px; }
            .rate-marker-layer { position:absolute; inset:0; pointer-events:none; }
            .rate-marker { position:absolute; transform:translate(-50%, -50%); display:flex; flex-direction:column; align-items:center; gap:2px; }
            .rate-dot { width:9px; height:9px; border-radius:50%; background:#1f4054; border:2px solid white; box-shadow:0 0 0 1px #1f4054; }
            .rate-label { font-size:11px; font-weight:700; color:#1f4054; background:rgba(255,255,255,.84); padding:0 2px; border-radius:3px; }
            .count-axis, .rate-axis { height:230px; display:flex; flex-direction:column; justify-content:space-between; color:#64748b; font-size:11px; padding-top:2px; }
            .count-axis { text-align:right; }
            .rate-axis { text-align:left; }
            .bin-label-row { display:flex; gap:10px; padding-top:8px; }
            .bin-label-cell { display:flex; flex-direction:column; align-items:center; }
            .bin-label { width:100%; margin-top:7px; color:#111827; font-size:11px; line-height:1.2; text-align:center; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
            .bin-stats { display:flex; flex-direction:column; gap:2px; align-items:center; margin-top:5px; color:#4b5563; font-size:11px; line-height:1.15; }
            .lineage-list { display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:12px; }
            .lineage-card { border:1px solid #dbe2ea; border-radius:8px; padding:10px; background:#fbfdff; }
            .lineage-head { display:flex; gap:8px; align-items:center; margin-bottom:6px; }
            .lineage-level { background:#1f4054; color:white; border-radius:999px; padding:2px 8px; font-size:11px; font-weight:800; }
            .lineage-name { font-weight:800; color:#111827; overflow-wrap:anywhere; }
            .lineage-steps { display:flex; flex-direction:column; gap:6px; margin-top:8px; }
            .lineage-step { display:grid; grid-template-columns:82px 1fr; gap:8px; align-items:start; background:#eef2f7; border-radius:6px; padding:7px; }
            .lineage-step-title { font-size:11px; font-weight:800; text-transform:uppercase; letter-spacing:.02em; color:#475569; }
            .lineage-step-source { color:#0f766e; }
            .lineage-step-rule { color:#1f4054; }
            .lineage-step-output { color:#7c3aed; }
            .lineage-step-body { font-size:12px; color:#111827; line-height:1.35; overflow-wrap:anywhere; }
            .lineage-meta { display:flex; flex-wrap:wrap; gap:8px; color:#64748b; font-size:11px; margin-top:6px; }
            .compact-panel { padding:14px; }
            .metric-row { display:grid; grid-template-columns:78px 1fr 52px; gap:10px; align-items:center; margin:9px 0; }
            .metric-label { color:#334155; font-size:12px; font-weight:700; }
            .metric-track { height:12px; background:#edf2f7; border-radius:999px; overflow:hidden; }
            .metric-fill { height:100%; background:#1f4054; border-radius:999px; }
            .metric-value { color:#111827; font-size:12px; text-align:right; font-variant-numeric:tabular-nums; }
            .dist-bars { display:flex; align-items:flex-end; gap:12px; min-height:240px; overflow-x:auto; padding:12px 4px 4px; border-top:1px solid #eef2f7; }
            .dist-column { min-width:72px; display:flex; flex-direction:column; align-items:center; justify-content:flex-end; }
            .dist-bar { width:34px; background:#1f4054; border-radius:4px 4px 0 0; }
            .report-page .simple-chart, .report-page .panel { margin-bottom:14px; }
            .report-section-label { margin:20px 0 10px; color:#0f172a; font-size:18px; font-weight:800; }
            .report-variable-list { display:flex; flex-direction:column; gap:16px; }
            .report-variable-card { padding:18px; }
            .report-variable-head { display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:8px; }
            .report-variable-title { margin:0; color:#0f172a; font-size:18px; font-weight:800; overflow-wrap:anywhere; }
            .report-chart-grid .simple-chart { min-height:420px; }
            .report-line-card { padding:16px; overflow:hidden; }
            .report-png-chart { width:100%; height:auto; display:block; border-radius:8px; }
            .report-chart-grid { padding:18px; }
            .report-roc-chart { max-width:880px; margin:0 auto; }
            .report-svg-chart { width:100%; height:340px; display:block; background:#fff; }
            .svg-grid { stroke:#eef2f7; stroke-width:1; }
            .svg-axis { stroke:#cbd5e1; stroke-width:1.2; }
            .svg-tick { fill:#506187; font-size:11px; font-family:Arial, sans-serif; }
            .svg-axis-title { fill:#334155; font-size:11px; font-weight:700; font-family:Arial, sans-serif; }
            .score-dist-line, .roc-line { filter:drop-shadow(0 1px 1px rgba(15, 23, 42, .12)); }
            .roc-baseline { stroke:#94a3b8; stroke-width:1.5; stroke-dasharray:5 5; }
            .export-status-wrap .export-progress-label { display:none; margin-top:10px; color:#334155; font-size:12px; font-weight:700; }
            .export-status-wrap .export-progress { display:none; margin-top:6px; height:8px; }
            .dash-loading .export-status-wrap .export-progress-label { display:block; }
            .dash-loading .export-status-wrap .export-progress { display:block; }
            @media (max-width: 768px) {
                .panel { padding:14px; }
                .step-title { gap:8px; }
                .step-number { width:24px; height:24px; flex-basis:24px; font-size:12px; }
                .section-title { font-size:16px; }
                .control-group-head { display:block; }
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""


if __name__ == "__main__":
    app.run(debug=False, dev_tools_ui=False, dev_tools_props_check=False)
