from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor


MISSING_LABEL = "Missing"


@dataclass
class SplitFrames:
    train: pd.DataFrame
    test: pd.DataFrame
    validation: pd.DataFrame


def parse_upload(contents: str, filename: str) -> pd.DataFrame:
    _, encoded = contents.split(",", 1)
    raw = base64.b64decode(encoded)
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(io.BytesIO(raw))
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(io.BytesIO(raw))
    if suffix == ".parquet":
        return pd.read_parquet(io.BytesIO(raw))
    raise ValueError("Upload a CSV, Excel, or Parquet file.")


def normalize_target(series: pd.Series) -> pd.Series:
    values = series.dropna().unique()
    if len(values) != 2:
        raise ValueError("Target must be binary with exactly two non-null values.")
    if set(values).issubset({0, 1, False, True}):
        return series.astype(int)
    ordered = sorted(values, key=lambda value: str(value))
    mapping = {ordered[0]: 0, ordered[1]: 1}
    return series.map(mapping).astype(int)


def stratified_split(
    df: pd.DataFrame,
    target: str,
    train_pct: int,
    test_pct: int,
    validation_pct: int,
    random_state: int = 42,
) -> SplitFrames:
    if train_pct + test_pct + validation_pct != 100:
        raise ValueError("Train, Test, and Validation percentages must sum to 100.")
    data = df.copy()
    data[target] = normalize_target(data[target])
    data = data.reset_index(drop=True)

    temp_pct = test_pct + validation_pct
    train, temp = train_test_split(
        data,
        test_size=temp_pct / 100,
        random_state=random_state,
        stratify=data[target],
    )
    if temp_pct == 0:
        return SplitFrames(train, temp.iloc[0:0], temp.iloc[0:0])
    if validation_pct == 0:
        return SplitFrames(train.reset_index(drop=True), temp.reset_index(drop=True), temp.iloc[0:0].reset_index(drop=True))
    if test_pct == 0:
        return SplitFrames(train.reset_index(drop=True), temp.iloc[0:0].reset_index(drop=True), temp.reset_index(drop=True))
    val_share_of_temp = validation_pct / temp_pct
    test, validation = train_test_split(
        temp,
        test_size=val_share_of_temp,
        random_state=random_state,
        stratify=temp[target],
    )
    return SplitFrames(train.reset_index(drop=True), test.reset_index(drop=True), validation.reset_index(drop=True))


def is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def candidate_numeric_edges(
    non_missing: pd.DataFrame,
    variable: str,
    target: str,
    bins: int,
    min_bin_share: float = 0.05,
) -> list[float]:
    if non_missing[variable].nunique() <= 1:
        return [-np.inf, np.inf]
    min_samples = max(20, int(len(non_missing) * float(min_bin_share or 0.05)))
    tree = DecisionTreeClassifier(
        max_leaf_nodes=int(bins),
        min_samples_leaf=min_samples,
        random_state=42,
    )
    tree.fit(non_missing[[variable]], non_missing[target])
    thresholds = sorted(t for t in tree.tree_.threshold if t != -2)
    if len(thresholds) != int(bins) - 1:
        quantiles = np.linspace(0, 1, int(bins) + 1)
        q_edges = sorted(set(non_missing[variable].quantile(quantiles).dropna().tolist()))
        thresholds = q_edges[1:-1]
    return [-np.inf] + thresholds + [np.inf]


def numeric_edges_summary(train: pd.DataFrame, variable: str, target: str, edges: list[float]) -> pd.DataFrame:
    labels = [numeric_bin_label(left, right) for left, right in zip(edges[:-1], edges[1:])]
    binned = pd.cut(train[variable], bins=edges, labels=labels, right=False, include_lowest=True)
    result = binned.astype("object").where(train[variable].notna(), MISSING_LABEL).astype(str)
    summary = (
        pd.DataFrame({"bin": result, "target": train[target].astype(int)})
        .groupby("bin", dropna=False, sort=False)
        .agg(total=("target", "size"), bads=("target", "sum"))
        .reset_index()
    )
    summary["goods"] = summary["total"] - summary["bads"]
    return add_woe_iv(summary)


def numeric_edges_iv(train: pd.DataFrame, variable: str, target: str, edges: list[float]) -> float:
    return float(numeric_edges_summary(train, variable, target, edges)["iv"].sum())


def candidate_min_share(summary: pd.DataFrame, total_rows: int) -> float:
    non_missing = summary[summary["bin"].astype(str) != MISSING_LABEL]
    if non_missing.empty or total_rows <= 0:
        return 1.0
    return float((non_missing["total"] / total_rows).min())


def nice_number(value: float, do_round: bool) -> float:
    if value <= 0 or not np.isfinite(value):
        return 1.0
    exponent = np.floor(np.log10(value))
    fraction = value / (10 ** exponent)
    if do_round:
        if fraction < 1.5:
            nice_fraction = 1
        elif fraction < 3:
            nice_fraction = 2
        elif fraction < 7:
            nice_fraction = 5
        else:
            nice_fraction = 10
    else:
        if fraction <= 1:
            nice_fraction = 1
        elif fraction <= 2:
            nice_fraction = 2
        elif fraction <= 5:
            nice_fraction = 5
        else:
            nice_fraction = 10
    return float(nice_fraction * (10 ** exponent))


def pretty_breaks(values: pd.Series, n_breaks: int) -> list[float]:
    clean = values.dropna().astype(float)
    clean = clean[np.isfinite(clean)]
    if clean.empty or clean.nunique() <= 1:
        return []
    min_value = float(clean.min())
    max_value = float(clean.max())
    if clean.nunique() < 10:
        candidates = sorted(clean.unique().tolist())
    else:
        span = nice_number(max_value - min_value, False)
        step = nice_number(span / max(int(n_breaks) - 1, 1), True)
        start = np.floor(min_value / step) * step
        end = np.ceil(max_value / step) * step
        candidates = np.arange(start, end + step * 0.5, step).tolist()
    interior = sorted({float(x) for x in candidates if min_value < float(x) < max_value})
    if not interior:
        quantiles = np.linspace(0, 1, min(int(n_breaks), clean.nunique()) + 1)
        q_values = clean.quantile(quantiles).dropna().tolist()
        interior = sorted({float(x) for x in q_values if min_value < float(x) < max_value})
    return interior


def scorecardpy_fine_breaks(non_missing: pd.DataFrame, variable: str, min_perc_fine_bin: float = 0.02) -> list[float]:
    values = non_missing[variable].dropna().astype(float)
    values = values[np.isfinite(values)]
    if values.nunique() <= 1:
        return []
    if values.nunique() < 10:
        trimmed = values
    else:
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            q1, q3 = values.quantile([0.01, 0.99])
            iqr = q3 - q1
        lower = q1 - 3 * iqr
        upper = q3 + 3 * iqr
        trimmed = values[(values >= lower) & (values <= upper)]
        if trimmed.empty:
            trimmed = values
    n_breaks = int(np.trunc(1 / max(float(min_perc_fine_bin or 0.02), 1e-6)))
    n_breaks = max(2, min(n_breaks, int(trimmed.nunique())))
    return pretty_breaks(trimmed, n_breaks)


def initial_fine_binning(non_missing: pd.DataFrame, variable: str, target: str, min_perc_fine_bin: float = 0.02) -> pd.DataFrame:
    breaks = [-np.inf] + scorecardpy_fine_breaks(non_missing, variable, min_perc_fine_bin) + [np.inf]
    breaks = sorted(set(breaks))
    if len(breaks) < 3:
        return pd.DataFrame(columns=["brkp", "bin", "good", "bad"])
    labels = [numeric_bin_label(left, right) for left, right in zip(breaks[:-1], breaks[1:])]
    binned = pd.cut(non_missing[variable], bins=breaks, labels=labels, right=False, include_lowest=True)
    init_bin = (
        pd.DataFrame({"bin": binned.astype(str), "target": non_missing[target].astype(int)})
        .groupby("bin", dropna=False, sort=False)
        .agg(good=("target", lambda x: int((x == 0).sum())), bad=("target", lambda x: int((x == 1).sum())))
        .reset_index()
    )
    init_bin["brkp"] = init_bin["bin"].map(lambda label: float(label.split(",", 1)[0].strip("[")))
    init_bin = init_bin[init_bin["good"] + init_bin["bad"] > 0].reset_index(drop=True)
    while len(init_bin[(init_bin["good"] == 0) | (init_bin["bad"] == 0)]) > 0 and len(init_bin) > 1:
        working = init_bin.copy()
        working["count"] = working["good"] + working["bad"]
        working["count_lag"] = working["count"].shift(1).fillna(len(non_missing) + 1)
        working["count_lead"] = working["count"].shift(-1).fillna(len(non_missing) + 1)
        working["merge_tolead"] = working["count_lag"] > working["count_lead"]
        row = working[(working["good"] == 0) | (working["bad"] == 0)].sort_values("count").iloc[0]
        idx = int(row.name)
        target_idx = idx + 1 if bool(row["merge_tolead"]) and idx < len(init_bin) - 1 else idx - 1
        if target_idx < 0:
            target_idx = 1
        target_brkp = init_bin.loc[target_idx, "brkp"]
        init_bin.loc[idx, "brkp"] = target_brkp
        init_bin = (
            init_bin.groupby("brkp", sort=True)
            .agg(bin=("bin", lambda x: "%,%".join(map(str, x))), good=("good", "sum"), bad=("bad", "sum"))
            .reset_index()
        )
    return init_bin


def fine_binning_candidate_summary(initial_binning: pd.DataFrame, breaks: list[float], total_rows: int) -> pd.DataFrame:
    labels = [numeric_bin_label(left, right) for left, right in zip(breaks[:-1], breaks[1:])]
    binned = pd.cut(initial_binning["brkp"], bins=breaks, labels=labels, right=False, include_lowest=True)
    summary = (
        initial_binning.assign(_bin=binned.astype(str))
        .groupby("_bin", sort=False)
        .agg(goods=("good", "sum"), bads=("bad", "sum"))
        .reset_index()
        .rename(columns={"_bin": "bin"})
    )
    summary["total"] = summary["goods"] + summary["bads"]
    summary["count_share"] = summary["total"] / max(total_rows, 1)
    return add_woe_iv(summary)


def scorecardpy_tree_edges(
    train: pd.DataFrame,
    variable: str,
    target: str,
    max_bins: int,
    min_bin_share: float,
    stop_limit: float,
    exact_bins: bool = False,
    min_perc_fine_bin: float = 0.02,
) -> tuple[list[float], float, list[dict[str, Any]]]:
    non_missing = train.loc[train[variable].notna(), [variable, target]].copy()
    initial_binning = initial_fine_binning(non_missing, variable, target, min_perc_fine_bin)
    if initial_binning.empty or len(initial_binning) <= 1:
        return [-np.inf, np.inf], 0.0, []

    current_edges = [-np.inf, np.inf]
    current_iv = 0.0
    trace: list[dict[str, Any]] = []
    max_bins = max(2, int(max_bins))
    fine_breaks = sorted(set(float(x) for x in initial_binning["brkp"].tolist() if np.isfinite(float(x))))

    while len(current_edges) - 1 < max_bins:
        candidates = []
        for break_value in fine_breaks:
            if any(np.isclose(float(break_value), float(existing), rtol=0, atol=1e-10) for existing in current_edges if np.isfinite(existing)):
                continue
            candidate_edges = sorted(current_edges[:-1] + [float(break_value)] + [np.inf])
            summary = fine_binning_candidate_summary(initial_binning, candidate_edges, len(non_missing))
            min_share = float(summary["count_share"].min()) if not summary.empty else 0.0
            if min_share < min_bin_share:
                continue
            iv = float(summary["iv"].sum())
            candidates.append((iv, min_share, candidate_edges, float(break_value)))
        if not candidates:
            break
        candidates.sort(key=lambda item: (item[0], item[3]), reverse=True)
        best_iv, min_share, best_edges, selected_break = candidates[0]
        gain_ratio = np.inf if current_iv <= 0 else (best_iv - current_iv) / max(abs(current_iv), 1e-9)
        trace.append(
            {
                "requested_bins": int(len(best_edges) - 1),
                "actual_bins": int(len(best_edges) - 1),
                "iv": float(best_iv),
                "min_bin_share": float(min_share),
                "iv_gain_ratio": None if not np.isfinite(gain_ratio) else float(gain_ratio),
                "selected_break": float(selected_break),
                "edges": serialize_edges(best_edges),
            }
        )
        previous_iv = current_iv
        current_edges = best_edges
        current_iv = best_iv
        if not exact_bins and previous_iv > 0 and gain_ratio < stop_limit:
            break

    return current_edges, current_iv, trace


def auto_bin(
    train: pd.DataFrame,
    variable: str,
    target: str,
    max_bins: int = 8,
    exact_bins: bool = False,
    min_bin_share: float = 0.05,
    stop_limit: float = 0.10,
) -> dict[str, Any]:
    series = train[variable]
    max_bins = int(max_bins or 5)
    min_bin_share = max(0.0, min(float(min_bin_share or 0.05), 0.49))
    stop_limit = max(0.0, float(stop_limit or 0.10))
    if is_numeric(series):
        non_missing = train.loc[series.notna(), [variable, target]].copy()
        candidates = []
        if non_missing[variable].nunique() <= 1:
            edges = [-np.inf, np.inf]
            selected_bins = 1
            selected_iv = 0.0
            mode = "single_bin"
        elif exact_bins:
            edges, selected_iv, candidates = scorecardpy_tree_edges(train, variable, target, max_bins, min_bin_share, stop_limit, exact_bins=True)
            selected_bins = len(edges) - 1
            mode = "exact"
        else:
            edges, selected_iv, candidates = scorecardpy_tree_edges(train, variable, target, max_bins, min_bin_share, stop_limit, exact_bins=False)
            selected_bins = len(edges) - 1
            mode = "scorecardpy_tree"
        return {
            "type": "numeric",
            "edges": serialize_edges(edges),
            "categories": [],
            "label": variable,
            "auto_bin_mode": mode,
            "requested_bins": int(max_bins),
            "selected_bins": int(selected_bins),
            "selected_iv": float(selected_iv),
            "max_candidate_iv": float(max(item["iv"] for item in candidates)) if candidates else float(selected_iv),
            "min_bin_share": float(min_bin_share),
            "stop_limit": float(stop_limit),
            "candidate_trace": candidates,
        }

    cats = series.astype("object").where(series.notna(), MISSING_LABEL).astype(str)
    bad_rates = train.assign(_cat=cats).groupby("_cat")[target].mean().sort_values(ascending=False)
    return {"type": "categorical", "edges": [], "categories": bad_rates.index.tolist(), "label": variable, "auto_bin_mode": "categorical_ordered", "requested_bins": int(max_bins)}


def parse_edges(text: str) -> list[str | float]:
    values = []
    for item in text.replace(";", ",").split(","):
        stripped = item.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if lower in {"-inf", "-infinity"}:
            values.append(-np.inf)
        elif lower in {"inf", "+inf", "infinity", "+infinity"}:
            values.append(np.inf)
        else:
            values.append(float(stripped))
    if len(values) < 2:
        raise ValueError("Provide at least two edges.")
    values = sorted(set(values))
    if values[0] != -np.inf:
        values = [-np.inf] + values
    if values[-1] != np.inf:
        values = values + [np.inf]
    return serialize_edges(values)


def serialize_edges(edges: list[float]) -> list[str | float]:
    serialized = []
    for edge in edges:
        if pd.isna(edge):
            continue
        if edge == -np.inf:
            serialized.append("-inf")
        elif edge == np.inf:
            serialized.append("inf")
        else:
            serialized.append(float(edge))
    return serialized


def deserialize_edges(edges: list[Any]) -> list[float]:
    values = []
    for edge in edges:
        if edge is None:
            continue
        if isinstance(edge, str):
            lower = edge.strip().lower()
            if lower in {"-inf", "-infinity"}:
                values.append(-np.inf)
                continue
            if lower in {"inf", "+inf", "infinity", "+infinity"}:
                values.append(np.inf)
                continue
        values.append(float(edge))
    if not values:
        return [-np.inf, np.inf]
    values = sorted(set(values))
    if values[0] != -np.inf:
        values.insert(0, -np.inf)
    if values[-1] != np.inf:
        values.append(np.inf)
    return values


def bin_series(series: pd.Series, config: dict[str, Any]) -> pd.Series:
    if config["type"] == "numeric":
        labels = []
        legacy_labels = []
        edges = deserialize_edges(config["edges"])
        for left, right in zip(edges[:-1], edges[1:]):
            labels.append(numeric_bin_label(left, right))
            legacy_labels.append(f"({format_edge(left)}, {format_edge(right)}]")
        binned = pd.cut(series, bins=edges, labels=labels, right=False, include_lowest=True)
        result = binned.astype("object").where(series.notna(), MISSING_LABEL).astype(str)
        merge_map = config.get("merge_map", {})
        if merge_map:
            legacy_lookup = dict(zip(labels, legacy_labels))
            result = result.map(lambda value: merge_map.get(str(value), merge_map.get(legacy_lookup.get(str(value), ""), str(value))))
        return result

    categories = series.astype("object").where(series.notna(), MISSING_LABEL).astype(str)
    known = set(config.get("categories", []))
    result = categories.where(categories.isin(known), "Other").astype(str)
    merge_map = config.get("merge_map", {})
    if merge_map:
        result = result.map(lambda value: merge_map.get(str(value), str(value)))
    return result


def format_edge(value: float) -> str:
    if value is None:
        return "Missing"
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in {"-inf", "-infinity"}:
            return "-inf"
        if lower in {"inf", "+inf", "infinity", "+infinity"}:
            return "inf"
        value = float(value)
    if value == -np.inf:
        return "-inf"
    if value == np.inf:
        return "inf"
    return f"{value:.6g}"


def numeric_bin_label(left: float, right: float) -> str:
    return f"[{format_edge(left)}, {format_edge(right)})"


def bin_summary(df: pd.DataFrame, variable: str, target: str, config: dict[str, Any]) -> pd.DataFrame:
    binned = bin_series(df[variable], config)
    summary = (
        pd.DataFrame({"bin": binned, "target": df[target].astype(int)})
        .groupby("bin", dropna=False, sort=False)
        .agg(total=("target", "size"), bads=("target", "sum"))
        .reset_index()
    )
    summary["goods"] = summary["total"] - summary["bads"]
    summary = add_woe_iv(summary)
    if config.get("type") == "categorical":
        summary = summary.sort_values(["bad_rate", "total"], ascending=[False, False]).reset_index(drop=True)
    elif config.get("type") == "numeric":
        ordered = numeric_bin_order(config)
        order_map = {label: idx for idx, label in enumerate(ordered)}
        summary["_order"] = summary["bin"].map(lambda value: order_map.get(value, len(order_map)))
        summary = summary.sort_values(["_order", "bin"]).drop(columns=["_order"]).reset_index(drop=True)
    return summary


def numeric_bin_order(config: dict[str, Any]) -> list[str]:
    edges = deserialize_edges(config.get("edges", []))
    labels = [numeric_bin_label(left, right) for left, right in zip(edges[:-1], edges[1:])]
    legacy_labels = [f"({format_edge(left)}, {format_edge(right)}]" for left, right in zip(edges[:-1], edges[1:])]
    labels.append(MISSING_LABEL)
    legacy_labels.append(MISSING_LABEL)
    merge_map = config.get("merge_map", {})
    if not merge_map:
        return labels
    ordered = []
    for label, legacy_label in zip(labels, legacy_labels):
        mapped = merge_map.get(label, merge_map.get(legacy_label, label))
        if mapped not in ordered:
            ordered.append(mapped)
    return ordered


def add_woe_iv(summary: pd.DataFrame) -> pd.DataFrame:
    data = summary.copy()
    total_goods = data["goods"].sum()
    total_bads = data["bads"].sum()
    use_smoothing = (data["goods"].eq(0) | data["bads"].eq(0)).any()
    goods = data["goods"] + (0.5 if use_smoothing else 0)
    bads = data["bads"] + (0.5 if use_smoothing else 0)
    goods_den = goods.sum() if use_smoothing else total_goods
    bads_den = bads.sum() if use_smoothing else total_bads
    data["bad_rate"] = data["bads"] / data["total"].replace(0, np.nan)
    data["dist_good"] = goods / max(goods_den, 1e-12)
    data["dist_bad"] = bads / max(bads_den, 1e-12)
    data["woe"] = np.log(data["dist_good"] / data["dist_bad"])
    data["iv"] = (data["dist_good"] - data["dist_bad"]) * data["woe"]
    data["smoothing"] = use_smoothing
    return data


def woe_map(train: pd.DataFrame, variable: str, target: str, config: dict[str, Any]) -> dict[str, float]:
    summary = bin_summary(train, variable, target, config)
    return dict(zip(summary["bin"], summary["woe"]))


def transform_woe(df: pd.DataFrame, train: pd.DataFrame, target: str, configs: dict[str, dict[str, Any]]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for variable, config in configs.items():
        mapping = woe_map(train, variable, target, config)
        out[variable] = bin_series(df[variable], config).map(mapping).fillna(0.0)
    return out


def make_interaction_feature(
    df: pd.DataFrame,
    item: dict[str, Any],
) -> pd.Series:
    parent = item["parent"]
    parent_config = item["parent_config"]
    rules = item.get("rules") or [
        {
            "parent_bin": item["parent_bin"],
            "child": item["child"],
            "child_config": item["child_config"],
        }
    ]
    parent_bins = bin_series(df[parent], parent_config)
    feature = pd.Series("Unconfigured parent bins", index=df.index, dtype="object")
    for rule in rules:
        child_bins = bin_series(df[rule["child"]], rule["child_config"])
        mask = parent_bins.eq(rule["parent_bin"])
        feature.loc[mask] = rule["parent_bin"] + " | " + child_bins.loc[mask].astype(str)
    merge_map = item.get("merge_map", {})
    if merge_map:
        feature = feature.map(lambda value: merge_map.get(str(value), str(value)))
    return feature.astype(str)


def add_interactions(
    splits: SplitFrames,
    target: str,
    base_configs: dict[str, dict[str, Any]],
    interactions: list[dict[str, Any]],
) -> tuple[SplitFrames, dict[str, dict[str, Any]]]:
    train = splits.train.copy()
    test = splits.test.copy()
    validation = splits.validation.copy()
    configs = dict(base_configs)
    for item in interactions:
        name = item["name"]
        parent_config = item.get("parent_config", base_configs.get(item["parent"]))
        if parent_config is None:
            raise ValueError(f"Missing parent binning config for interaction {name}.")
        item = dict(item)
        item["parent_config"] = parent_config
        for frame in [train, test, validation]:
            frame[name] = make_interaction_feature(frame, item)
        configs[name] = {"type": "categorical", "edges": [], "categories": sorted(train[name].astype(str).unique()), "label": name}
    return SplitFrames(train, test, validation), configs


def fit_model(
    splits: SplitFrames,
    target: str,
    configs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    x_train = transform_woe(splits.train, splits.train, target, configs)
    y_train = splits.train[target].astype(int)
    active = [col for col in x_train.columns if x_train[col].nunique(dropna=False) > 1]
    if not active:
        raise ValueError("No selected variables have variation after WoE transformation.")
    x_train = sm.add_constant(x_train[active], has_constant="add")
    model = sm.Logit(y_train, x_train).fit(disp=False, maxiter=200)

    vif_rows = []
    vif_x = x_train.drop(columns=["const"], errors="ignore")
    for idx, col in enumerate(vif_x.columns):
        vif_rows.append({"variable": col, "vif": float(variance_inflation_factor(vif_x.values, idx)) if vif_x.shape[1] > 1 else 1.0})

    metrics = []
    predictions = {}
    for label, frame in [("Train", splits.train), ("Test", splits.test), ("Validation", splits.validation)]:
        if frame.empty:
            continue
        x = transform_woe(frame, splits.train, target, {k: configs[k] for k in active})
        x = sm.add_constant(x, has_constant="add")
        x = x.reindex(columns=x_train.columns, fill_value=0.0)
        pred = model.predict(x)
        predictions[label] = pred
        metrics.append(performance_metrics(label, frame[target].astype(int), pred))

    coef = model.params.reset_index()
    coef.columns = ["variable", "coefficient"]
    coef["sign"] = np.where(coef["coefficient"] >= 0, "+", "-")

    return {
        "model": model,
        "active_variables": active,
        "coefficients": coef,
        "vif": pd.DataFrame(vif_rows),
        "metrics": pd.DataFrame(metrics),
        "predictions": predictions,
        "x_train_columns": x_train.columns.tolist(),
    }


def performance_metrics(label: str, y_true: pd.Series, y_score: pd.Series) -> dict[str, Any]:
    if y_true.empty or y_true.nunique() < 2:
        return {"dataset": label, "auc": np.nan, "gini": np.nan, "ks": np.nan}
    auc = roc_auc_score(y_true, y_score) if y_true.nunique() == 2 else np.nan
    fpr, tpr, _ = roc_curve(y_true, y_score)
    ks = float(np.max(np.abs(tpr - fpr)))
    return {"dataset": label, "auc": auc, "gini": 2 * auc - 1 if pd.notna(auc) else np.nan, "ks": ks}


def scorecard_points(
    model_result: dict[str, Any],
    train: pd.DataFrame,
    target: str,
    configs: dict[str, dict[str, Any]],
    base_score: float,
    base_odds: float,
    pdo: float,
) -> pd.DataFrame:
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    rows = [{"variable": "Intercept", "bin": "All", "woe": 1.0, "coefficient": model_result["model"].params["const"], "points": int(round(offset - factor * model_result["model"].params["const"]))}]
    for variable in model_result["active_variables"]:
        mapping = woe_map(train, variable, target, configs[variable])
        coef = model_result["model"].params[variable]
        for bin_label, woe in mapping.items():
            rows.append(
                {
                    "variable": variable,
                    "bin": bin_label,
                    "woe": woe,
                    "coefficient": coef,
                    "points": int(round(-factor * coef * woe)),
                }
            )
    return pd.DataFrame(rows)


def calculate_scores(
    model_result: dict[str, Any],
    df: pd.DataFrame,
    train: pd.DataFrame,
    target: str,
    configs: dict[str, dict[str, Any]],
    base_score: float,
    base_odds: float,
    pdo: float,
) -> pd.DataFrame:
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    active_configs = {k: configs[k] for k in model_result["active_variables"]}
    x = transform_woe(df, train, target, active_configs)
    linear = model_result["model"].params["const"]
    for variable in model_result["active_variables"]:
        linear = linear + model_result["model"].params[variable] * x[variable]
    probability_bad = 1 / (1 + np.exp(-linear))
    raw_score = offset - factor * linear
    out = pd.DataFrame(
        {
            "target": df[target].astype(int),
            "probability_bad": probability_bad,
            "raw_score": raw_score,
            "score": raw_score.round().astype(int),
        }
    )
    return out


def make_bin_chart(summary: pd.DataFrame, title: str) -> go.Figure:
    if summary.empty:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text=title, x=0.01, xanchor="left", font=dict(size=17)),
            template="plotly_white",
            margin=dict(l=60, r=70, t=85, b=70),
            height=420,
        )
        return fig

    data = summary.copy()
    total_rows = max(float(data["total"].sum()), 1.0)
    data["bin_share"] = data["total"] / total_rows
    data["bar_label"] = data.apply(lambda row: f"{int(row['total']):,}<br>{row['bin_share']:.1%}", axis=1)
    data["short_bin"] = data["bin"].map(short_label)
    data["x_pos"] = list(range(len(data)))
    customdata = np.stack([data["bin"], data["total"], data["bin_share"], data["bad_rate"], data["iv"]], axis=-1)
    total_iv = float(data["iv"].sum())
    ymax = max(float(data["total"].max()) * 1.3, 1.0)

    fig = go.Figure()
    fig.add_bar(
        x=data["x_pos"],
        y=data["goods"],
        name="Goods",
        marker_color="#14a38b",
        customdata=customdata,
        hovertemplate="Bin: %{customdata[0]}<br>Goods: %{y:,}<br>Total: %{customdata[1]:,}<br>Share: %{customdata[2]:.1%}<br>Bad rate: %{customdata[3]:.1%}<br>IV: %{customdata[4]:.4f}<extra></extra>",
    )
    fig.add_bar(
        x=data["x_pos"],
        y=data["bads"],
        name="Bads",
        marker_color="#e85d4f",
        customdata=customdata,
        hovertemplate="Bin: %{customdata[0]}<br>Bads: %{y:,}<br>Total: %{customdata[1]:,}<br>Share: %{customdata[2]:.1%}<br>Bad rate: %{customdata[3]:.1%}<br>IV: %{customdata[4]:.4f}<extra></extra>",
    )
    fig.add_scatter(
        x=data["x_pos"],
        y=data["bad_rate"],
        yaxis="y2",
        name="Bad Rate",
        mode="lines+markers+text",
        text=data["bad_rate"].map(lambda value: f"{value:.1%}"),
        textposition="middle right",
        line=dict(color="#1f4054", width=3),
        marker=dict(size=8, color="#1f4054"),
        customdata=customdata,
        hovertemplate="Bin: %{customdata[0]}<br>Bad rate: %{y:.2%}<extra></extra>",
    )
    fig.add_scatter(
        x=data["x_pos"],
        y=data["total"],
        mode="text",
        text=data["bar_label"],
        textposition="top center",
        textfont=dict(size=11, color="#17202a"),
        showlegend=False,
        hoverinfo="skip",
    )
    for _, row in data.iterrows():
        fig.add_annotation(
            x=row["x_pos"],
            y=-0.2,
            xref="x",
            yref="paper",
            text=f"IV {row['iv']:.3f}",
            showarrow=False,
            font=dict(size=10, color="#5f6b7a"),
            align="center",
        )
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sup>Total IV: {total_iv:.4f}</sup>",
            x=0.01,
            xanchor="left",
            font=dict(size=17, color="#17202a"),
        ),
        template="plotly_white",
        barmode="stack",
        bargap=0.28,
        margin=dict(l=58, r=76, t=105, b=118),
        yaxis=dict(title="Count", range=[0, ymax], gridcolor="#edf1f5", zeroline=False),
        yaxis2=dict(
            title="Bad Rate",
            overlaying="y",
            side="right",
            tickformat=".0%",
            range=[0, min(1, max(float(data["bad_rate"].max()) * 1.35, 0.12))],
            showgrid=False,
        ),
        legend=dict(orientation="h", y=1.12, x=0.01, xanchor="left", bgcolor="rgba(255,255,255,0.85)"),
        height=450,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(color="#17202a", size=13),
        hovermode="x unified",
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=data["x_pos"],
        ticktext=data["short_bin"],
        tickangle=0,
        automargin=True,
        title=None,
    )
    return fig


def short_label(value: Any, limit: int = 18) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "..."


def dataframe_to_json(df: pd.DataFrame) -> str:
    return df.to_json(date_format="iso", orient="split")


def dataframe_from_json(payload: str | None) -> pd.DataFrame | None:
    if not payload:
        return None
    return pd.read_json(io.StringIO(payload), orient="split")


def write_excel(scorecard: pd.DataFrame, path: Path) -> None:
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        scorecard.to_excel(writer, index=False, sheet_name="Scorecard")
        workbook = writer.book
        sheet = writer.sheets["Scorecard"]
        header_fmt = workbook.add_format({"bold": True, "bg_color": "#1f2937", "font_color": "white"})
        for col, name in enumerate(scorecard.columns):
            sheet.write(0, col, name, header_fmt)
            sheet.set_column(col, col, max(12, min(45, int(scorecard[name].astype(str).str.len().max()) + 2)))


def write_report(
    path: Path,
    scorecard: pd.DataFrame,
    coefficients: pd.DataFrame,
    vif: pd.DataFrame,
    metrics: pd.DataFrame,
    configs: dict[str, dict[str, Any]],
) -> tuple[Path, str]:
    css = """
    <style>
    body{font-family:Arial,sans-serif;color:#17202a;margin:36px}
    h1,h2{color:#123047}
    table{border-collapse:collapse;width:100%;margin:12px 0 24px}
    th{background:#123047;color:white;text-align:left}
    td,th{border:1px solid #ccd4dc;padding:7px;font-size:12px}
    .bad{color:#b91c1c;font-weight:bold}
    pre{background:#f4f7fa;padding:12px;white-space:pre-wrap}
    </style>
    """
    html = f"""
    <html><head><meta charset="utf-8">{css}</head><body>
    <h1>Credit Scorecard Development Report</h1>
    <p>Generated {datetime.now().strftime("%Y-%m-%d %H:%M")}</p>
    <h2>Performance</h2>{metrics.to_html(index=False, float_format=lambda x: f"{x:.4f}")}
    <h2>Coefficients</h2>{coefficients.to_html(index=False, float_format=lambda x: f"{x:.6f}")}
    <h2>VIF Audit</h2>{vif.to_html(index=False, float_format=lambda x: f"{x:.3f}")}
    <h2>Scorecard</h2>{scorecard.to_html(index=False, float_format=lambda x: f"{x:.6f}")}
    <h2>Binning Decisions</h2><pre>{json.dumps(configs, indent=2, default=str)}</pre>
    </body></html>
    """
    path.write_text(html, encoding="utf-8")
    try:
        from weasyprint import HTML

        pdf_path = path.with_suffix(".pdf")
        HTML(string=html).write_pdf(pdf_path)
        return pdf_path, "PDF report generated"
    except Exception as exc:
        return path, f"HTML report generated; PDF skipped because WeasyPrint native dependencies are unavailable ({exc.__class__.__name__})."
