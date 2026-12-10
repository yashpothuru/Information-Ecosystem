"""Previous-quarter cross-sectional forecasts for Table 8, Panel B.

No reported estimates, historical-mean benchmarks, full-sample transforms, or
expanding-window fallbacks are used here. Quarters are calendar quarters.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


BASE_FEATURES = [
    "lag_y", "log_assets", "market_to_book", "leverage", "tangibility",
    "firm_age", "macro_score",
]
FOCAL_FEATURES = BASE_FEATURES + ["focal_score"]
COMBINED_FEATURES = FOCAL_FEATURES + ["ecosystem_score"]
METADATA = [
    "firm_id", "predictor_quarter", "target_quarter", "outcome",
    "forecast_origin", "predictors_available_at", "target_available_at",
    "first_text_published_at", "last_text_published_at", "model_revision",
]


def _quarter(value: Any) -> pd.Period:
    """Parse exact YYYYQn notation instead of accepting ambiguous dates."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}Q[1-4]", value):
        raise ValueError(f"Expected calendar quarter YYYYQn; got {value!r}")
    return pd.Period(value, freq="Q-DEC")


def _timestamp(value: Any, name: str, *, date_end: bool = False) -> pd.Timestamp:
    if value is None or str(value).strip() == "":
        raise ValueError(f"{name} must be an explicit date or UTC timestamp")
    try:
        result = pd.to_datetime(value, utc=True, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name}: {value!r}") from exc
    if pd.isna(result):
        raise ValueError(f"{name} cannot be missing")
    if date_end and isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        result += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return result


def _configuration(config: dict) -> dict:
    """Shared configuration checks used by forecasting and evaluation."""
    settings = config.get("forecast", {})
    basis = settings.get("window_basis")
    if basis not in {"target_quarter", "predictor_quarter"}:
        raise ValueError("forecast.window_basis must explicitly be target_quarter or predictor_quarter")
    if settings.get("estimation_lag_quarters") != 1:
        raise ValueError("Only estimation_lag_quarters=1 implements the stated paper method")
    minimums = {}
    for name, default in [("min_train_firms", 30), ("min_test_firms", 10)]:
        value = settings.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"forecast.{name} must be an integer of at least 2")
        minimums[name] = value
    outcomes = config.get("outcomes", ["roa", "volatility", "return"])
    if not isinstance(outcomes, list) or not outcomes or len(set(outcomes)) != len(outcomes):
        raise ValueError("outcomes must be a nonempty list without duplicates")
    if not set(outcomes).issubset({"roa", "volatility", "return"}):
        raise ValueError("Allowed outcomes are roa, volatility, return")
    windows = config.get("windows")
    if not isinstance(windows, list) or not windows:
        raise ValueError("At least one evaluation window is required")
    parsed = []
    seen_ids = set()
    quarters = set()
    for window in windows:
        ident = window.get("id")
        if not isinstance(ident, str) or not ident.strip() or ident in seen_ids or ident == "all_post_cutoff":
            raise ValueError("Window ids must be nonempty, unique, and not all_post_cutoff")
        seen_ids.add(ident)
        lo, hi = _quarter(window.get("start")), _quarter(window.get("end"))
        if lo > hi:
            raise ValueError(f"Window {ident}: start is after end")
        qs = list(pd.period_range(lo, hi, freq="Q-DEC"))
        overlap = quarters.intersection(qs)
        if overlap:
            raise ValueError(f"Evaluation windows overlap at {', '.join(str(q) for q in sorted(overlap))}")
        quarters.update(qs)
        parsed.append({"id": ident, "label": str(window.get("label", ident)),
                       "start": str(lo), "end": str(hi), "quarters": qs})
    revision = str(config.get("model", {}).get("revision", "")).strip()
    placeholder = revision.lower()
    if (not revision or placeholder in {"todo", "tbd", "unknown", "main", "latest", "head", "none", "null", "n/a", "unpinned"}
            or any(term in placeholder for term in ("replace", "placeholder", "your_", "<", ">"))):
        raise ValueError("model.revision must identify the actual checkpoint; replace the placeholder")
    return {
        "basis": basis, "outcomes": outcomes, "windows": parsed,
        "quarters": sorted(quarters), "revision": revision,
        "cutoff": _timestamp(config.get("model", {}).get("knowledge_cutoff"),
                             "model.knowledge_cutoff", date_end=True),
        "data_as_of": _timestamp(config.get("data_as_of"), "data_as_of", date_end=True),
        **minimums,
    }


def _dates(series: pd.Series, name: str, *, allow_missing: bool = False, date_end: bool = False) -> pd.Series:
    try:
        # Elementwise parsing permits a CSV to mix ISO date and ISO UTC timestamp
        # strings without pandas inferring the format from the first row.
        result = series.map(lambda x: pd.NaT if pd.isna(x) or str(x).strip() == ""
                            else _timestamp(x, name, date_end=date_end))
        result = pd.to_datetime(result, utc=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid values in {name}: {exc}") from exc
    if not allow_missing and result.isna().any():
        raise ValueError(f"{name} contains missing timestamps")
    return result


def _validated_panel(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    required = METADATA + ["realized_y"] + COMBINED_FEATURES
    missing = sorted(set(required) - set(panel.columns))
    if missing:
        raise ValueError(f"Panel is missing columns: {', '.join(missing)}")
    df = panel.copy()
    if df.empty:
        raise ValueError("Panel is empty")
    if df["firm_id"].isna().any() or df["firm_id"].astype(str).str.strip().eq("").any():
        raise ValueError("firm_id cannot be blank")
    df["firm_id"] = df["firm_id"].astype(str)
    if df.duplicated(["firm_id", "predictor_quarter", "outcome"]).any():
        raise ValueError("Duplicate firm_id/predictor_quarter/outcome rows")
    if df["outcome"].isna().any() or not set(df["outcome"]).issubset({"roa", "volatility", "return"}):
        raise ValueError("Panel contains an invalid outcome")
    if df["model_revision"].isna().any() or not df["model_revision"].astype(str).eq(cfg["revision"]).all():
        raise ValueError("Every model_revision must exactly match config model.revision")
    df["_predictor"] = df["predictor_quarter"].map(_quarter)
    df["_target"] = df["target_quarter"].map(_quarter)
    if not (df["_target"] == df["_predictor"] + 1).all():
        raise ValueError("target_quarter must be exactly predictor_quarter + 1")
    df["forecast_origin"] = _dates(df["forecast_origin"], "forecast_origin")
    for name in ["first_text_published_at", "last_text_published_at"]:
        df[name] = _dates(df[name], name, date_end=True)
    for name in ["predictors_available_at", "target_available_at"]:
        df[name] = _dates(df[name], name, allow_missing=True, date_end=True)
    for name in COMBINED_FEATURES + ["realized_y"]:
        df[name] = pd.to_numeric(df[name], errors="raise")
    target_end = df["_target"].map(lambda q: q.end_time.tz_localize("UTC"))
    if (df["target_available_at"].notna() & (df["target_available_at"] < target_end)).any():
        raise ValueError("target_available_at cannot precede the end of its outcome quarter")
    for (quarter, outcome), group in df.groupby(["predictor_quarter", "outcome"]):
        if group["forecast_origin"].nunique() != 1:
            raise ValueError(f"{quarter}/{outcome}: expected one common forecast_origin")
        p = _quarter(quarter)
        start = p.start_time.tz_localize("UTC")
        end_day = p.end_time.normalize().tz_localize("UTC")
        next_start = (p + 1).start_time.tz_localize("UTC")
        origin = group["forecast_origin"].iloc[0]
        if origin < end_day or origin > next_start:
            raise ValueError(f"{quarter}/{outcome}: forecast_origin must be on the final predictor-quarter day or at target-quarter start")
        first, last = group["first_text_published_at"], group["last_text_published_at"]
        if ((first < start) | (last >= next_start) | (first > last)).any():
            raise ValueError(f"{quarter}/{outcome}: text timestamps must be ordered within the predictor quarter")
    df["_finite_predictors"] = np.isfinite(df[COMBINED_FEATURES].to_numpy(dtype=float)).all(axis=1)
    # Aggregate availability must include every predictor and every text.
    df["_predictors_known"] = (
        df["predictors_available_at"].notna()
        & (df["predictors_available_at"] <= df["forecast_origin"])
        & (df["last_text_published_at"] <= df["forecast_origin"])
        & (df["last_text_published_at"] <= df["predictors_available_at"])
    )
    df["_evaluation"] = df["_target"] if cfg["basis"] == "target_quarter" else df["_predictor"]
    return df


def _ols(train: pd.DataFrame, test: pd.DataFrame, features: list[str], label: str) -> tuple[np.ndarray, np.ndarray]:
    x_train = np.column_stack([np.ones(len(train)), train[features].to_numpy(dtype=float)])
    x_test = np.column_stack([np.ones(len(test)), test[features].to_numpy(dtype=float)])
    if len(train) <= x_train.shape[1]:
        raise ValueError(f"{label}: need more training firms than coefficients ({x_train.shape[1]})")
    coefficients, _, rank, _ = np.linalg.lstsq(x_train, train["realized_y"].to_numpy(dtype=float), rcond=None)
    if rank != x_train.shape[1]:
        raise ValueError(f"{label}: training design is rank deficient ({rank}/{x_train.shape[1]}); check constant/collinear controls")
    predictions = x_test @ coefficients
    if not np.isfinite(coefficients).all() or not np.isfinite(predictions).all():
        raise ValueError(f"{label}: non-finite OLS output")
    return predictions, coefficients


def forecast(panel: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return predictions, coefficients, and per-quarter timing/sample audit.

    For predictor quarter q, coefficients use only the q-1 cross-section,
    whose target is q. Its labels must have been released by the current
    forecast origin. Both specifications share training and test observations.
    Test outcomes are retained for later evaluation, never used for fitting or
    prediction selection. Missing realized outcomes do not suppress forecasts.
    """
    cfg = _configuration(config)
    df = _validated_panel(panel, cfg)
    forecasts, coefficient_rows, audit_rows = [], [], []
    for outcome in cfg["outcomes"]:
        one = df[df["outcome"] == outcome]
        for evaluation_q in cfg["quarters"]:
            q = evaluation_q - 1 if cfg["basis"] == "target_quarter" else evaluation_q
            target_q = q + 1
            test_all = one[one["_predictor"] == q].copy()
            train_all = one[one["_predictor"] == q - 1].copy()
            context = f"{outcome}/{evaluation_q} ({cfg['basis']})"
            if test_all.empty:
                raise ValueError(f"{context}: missing test predictor quarter {q}")
            if train_all.empty:
                raise ValueError(f"{context}: missing required training predictor quarter {q - 1}; no fallback is permitted")
            origin = test_all["forecast_origin"].iloc[0]
            if origin > cfg["data_as_of"]:
                raise ValueError(f"{context}: forecast_origin exceeds data_as_of")
            predictor_ok = test_all["_finite_predictors"] & test_all["_predictors_known"]
            test = test_all.loc[predictor_ok].copy()
            if (test["first_text_published_at"] <= cfg["cutoff"]).any():
                raise ValueError(f"{context}: evaluated disclosures are not strictly after the model knowledge cutoff")
            if len(test) < cfg["min_test_firms"]:
                raise ValueError(f"{context}: only {len(test)} eligible test firms; need {cfg['min_test_firms']}")
            finite_y = np.isfinite(train_all["realized_y"].to_numpy(dtype=float))
            labels_known = train_all["target_available_at"].notna() & (train_all["target_available_at"] <= origin)
            train_ok = train_all["_finite_predictors"] & train_all["_predictors_known"] & finite_y & labels_known
            train = train_all.loc[train_ok].copy()
            if len(train) < cfg["min_train_firms"]:
                raise ValueError(
                    f"{context}: only {len(train)} eligible training firms in {q - 1}; "
                    f"need {cfg['min_train_firms']}. Labels unavailable at origin: {int((~labels_known).sum())}. "
                    "Do not substitute an earlier quarter or backdate release timestamps."
                )
            output = test[METADATA + ["realized_y"]].copy()
            output["evaluation_quarter"] = str(evaluation_q)
            output["window_basis"] = cfg["basis"]
            output["train_predictor_quarter"] = str(q - 1)
            output["train_target_quarter"] = str(q)
            output["n_train"] = len(train)
            for name, features in [("focal", FOCAL_FEATURES), ("combined", COMBINED_FEATURES)]:
                values, coefficients = _ols(train, test, features, f"{context}/{name}")
                output[f"pred_{name}"] = values
                for term, coefficient in zip(["const"] + features, coefficients):
                    coefficient_rows.append({
                        "model": name, "outcome": outcome, "evaluation_quarter": str(evaluation_q),
                        "predictor_quarter": str(q), "target_quarter": str(target_q),
                        "train_predictor_quarter": str(q - 1), "train_target_quarter": str(q),
                        "forecast_origin": origin, "term": term, "value": float(coefficient),
                        "n_train": len(train), "model_revision": cfg["revision"],
                    })
            forecasts.append(output)
            audit_rows.append({
                "outcome": outcome, "evaluation_quarter": str(evaluation_q), "window_basis": cfg["basis"],
                "predictor_quarter": str(q), "target_quarter": str(target_q),
                "train_predictor_quarter": str(q - 1), "train_target_quarter": str(q),
                "forecast_origin": origin, "data_as_of": cfg["data_as_of"],
                "model_revision": cfg["revision"], "knowledge_cutoff": cfg["cutoff"],
                "n_train_input": len(train_all), "n_train_used": len(train),
                "n_train_excluded": len(train_all) - len(train),
                "n_train_labels_unavailable": int((~labels_known).sum()),
                "n_train_y_nonfinite": int((~finite_y).sum()),
                "n_train_predictors_nonfinite": int((~train_all["_finite_predictors"]).sum()),
                "n_train_predictors_unavailable": int((~train_all["_predictors_known"]).sum()),
                "n_test_input": len(test_all), "n_test_predicted": len(test),
                "n_test_excluded": len(test_all) - len(test),
                "n_test_predictors_nonfinite": int((~test_all["_finite_predictors"]).sum()),
                "n_test_predictors_unavailable": int((~test_all["_predictors_known"]).sum()),
                "latest_training_label_available_at": train["target_available_at"].max(),
                "earliest_test_text_published_at": test["first_text_published_at"].min(),
                "latest_test_text_published_at": test["last_text_published_at"].max(),
            })
    predictions = pd.concat(forecasts, ignore_index=True).sort_values(["outcome", "evaluation_quarter", "firm_id"]).reset_index(drop=True)
    return predictions, pd.DataFrame(coefficient_rows), pd.DataFrame(audit_rows)
