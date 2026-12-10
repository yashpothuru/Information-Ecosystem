"""Cross-sectional, equal-quarter OOS evaluation, independently of forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .forecast import _configuration, _dates, _quarter


def evaluate(predictions: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return quarterly diagnostics and window means for focal and combined models.

    Outcomes and forecasts are separately demeaned on the SAME eligible firms
    within each quarter. Negative R² and negative incremental R² are retained.
    An incomplete expected quarter, too-small sample, or zero SST raises an
    error instead of silently changing an evaluation window.
    """
    cfg = _configuration(config)
    required = ["firm_id", "outcome", "predictor_quarter", "target_quarter",
                "evaluation_quarter", "window_basis", "realized_y",
                "target_available_at", "pred_focal", "pred_combined"]
    missing = sorted(set(required) - set(predictions.columns))
    if missing:
        raise ValueError(f"Predictions are missing columns: {', '.join(missing)}")
    df = predictions.copy()
    if df.empty:
        raise ValueError("No predictions to evaluate")
    if df["firm_id"].isna().any() or df["firm_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Prediction firm_id cannot be blank")
    df["firm_id"] = df["firm_id"].astype(str)
    if df["outcome"].isna().any() or not set(df["outcome"]).issubset({"roa", "volatility", "return"}):
        raise ValueError("Predictions contain an invalid outcome")
    if "model_revision" in df and not df["model_revision"].eq(cfg["revision"]).all():
        raise ValueError("Prediction model_revision does not match configuration")
    if df.duplicated(["firm_id", "outcome", "predictor_quarter"]).any():
        raise ValueError("Duplicate predictions for firm_id/outcome/predictor_quarter")
    if not df["window_basis"].eq(cfg["basis"]).all():
        raise ValueError("Prediction window_basis does not match configuration")
    df["_predictor"] = df["predictor_quarter"].map(_quarter)
    df["_target"] = df["target_quarter"].map(_quarter)
    df["_evaluation"] = df["evaluation_quarter"].map(_quarter)
    if not (df["_target"] == df["_predictor"] + 1).all():
        raise ValueError("Prediction target_quarter must equal predictor_quarter + 1")
    selected = df["_target"] if cfg["basis"] == "target_quarter" else df["_predictor"]
    if not (selected == df["_evaluation"]).all():
        raise ValueError("evaluation_quarter is inconsistent with window_basis")
    df["target_available_at"] = _dates(df["target_available_at"], "target_available_at", allow_missing=True, date_end=True)
    target_end = df["_target"].map(lambda q: q.end_time.tz_localize("UTC"))
    if (df["target_available_at"].notna() & (df["target_available_at"] < target_end)).any():
        raise ValueError("target_available_at cannot precede the end of its outcome quarter")
    for name in ["realized_y", "pred_focal", "pred_combined"]:
        df[name] = pd.to_numeric(df[name], errors="raise")
    rows = []
    for outcome in cfg["outcomes"]:
        for quarter in cfg["quarters"]:
            all_rows = df[(df["outcome"] == outcome) & (df["_evaluation"] == quarter)]
            context = f"{outcome}/{quarter} ({cfg['basis']})"
            if all_rows.empty:
                raise ValueError(f"{context}: missing expected evaluation quarter")
            known = all_rows["target_available_at"].notna() & (all_rows["target_available_at"] <= cfg["data_as_of"])
            finite = np.isfinite(all_rows[["realized_y", "pred_focal", "pred_combined"]].to_numpy(dtype=float)).all(axis=1)
            part = all_rows.loc[known & finite]
            if len(part) < cfg["min_test_firms"]:
                raise ValueError(f"{context}: only {len(part)} evaluable common firms as of {cfg['data_as_of']}; need {cfg['min_test_firms']}")
            y = part["realized_y"].to_numpy(dtype=float)
            centered_y = y - y.mean()
            sst = float(centered_y @ centered_y)
            if not np.isfinite(sst) or sst <= 0:
                raise ValueError(f"{context}: realized cross-sectional variance is zero or non-finite")
            result = {
                "outcome": outcome, "evaluation_quarter": str(quarter), "window_basis": cfg["basis"],
                "predictor_quarter": str(part["_predictor"].iloc[0]),
                "target_quarter": str(part["_target"].iloc[0]),
                "n_predictions": len(all_rows), "n_firms": len(part),
                "n_excluded": len(all_rows) - len(part),
                "n_targets_unavailable": int((~known).sum()), "n_nonfinite": int((~finite).sum()),
                "sst": sst, "mean_realized_y": float(y.mean()), "data_as_of": cfg["data_as_of"],
            }
            for model in ["focal", "combined"]:
                yhat = part[f"pred_{model}"].to_numpy(dtype=float)
                centered_yhat = yhat - yhat.mean()
                errors = centered_y - centered_yhat
                sse = float(errors @ errors)
                r2 = 1.0 - sse / sst
                if not np.isfinite(r2):
                    raise ValueError(f"{context}/{model}: non-finite R²")
                result[f"sse_{model}"] = sse
                result[f"r2_{model}"] = r2
                result[f"mean_pred_{model}"] = float(yhat.mean())
            result["delta_ecosystem"] = result["r2_combined"] - result["r2_focal"]
            rows.append(result)
    quarterly = pd.DataFrame(rows).sort_values(["outcome", "evaluation_quarter"]).reset_index(drop=True)
    combined = {
        "id": "all_post_cutoff", "label": "All configured post-cutoff quarters",
        "start": str(cfg["quarters"][0]), "end": str(cfg["quarters"][-1]),
        "quarters": cfg["quarters"],
    }
    summaries = []
    for window in cfg["windows"] + [combined]:
        quarters = {str(q) for q in window["quarters"]}
        for outcome in cfg["outcomes"]:
            part = quarterly[(quarterly["outcome"] == outcome) & quarterly["evaluation_quarter"].isin(quarters)]
            if len(part) != len(quarters):
                raise ValueError(f"{window['id']}/{outcome}: incomplete window")
            # Equal weight per quarter, never per firm or per named window.
            focal = float(part["r2_focal"].mean())
            both = float(part["r2_combined"].mean())
            summaries.append({
                "window_id": window["id"], "label": window["label"],
                "start": window["start"], "end": window["end"], "outcome": outcome,
                "window_basis": cfg["basis"], "n_quarters": len(part),
                "n_firm_quarters": int(part["n_firms"].sum()),
                "min_firms_per_quarter": int(part["n_firms"].min()),
                "max_firms_per_quarter": int(part["n_firms"].max()),
                "r2_focal": focal, "r2_combined": both, "delta_ecosystem": both - focal,
                "data_as_of": cfg["data_as_of"],
            })
    return quarterly, pd.DataFrame(summaries)
