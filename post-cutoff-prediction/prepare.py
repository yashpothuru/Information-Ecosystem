

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


OUTCOMES = {"roa", "volatility", "return"}
KEY = ["firm_id", "predictor_quarter", "outcome"]
CONTROLS = ["lag_y", "log_assets", "market_to_book", "leverage", "tangibility", "firm_age"]


def _read(source) -> pd.DataFrame:
    # Read identifiers as strings, including identifiers that contain leading zeros.
    return source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source, dtype=str)


def _require(frame, columns, name):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")


def _identifiers(frame, columns, name):
    _require(frame, columns, name)
    for col in columns:
        if frame[col].isna().any() or frame[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"{name}: blank {col}")
        frame[col] = frame[col].astype(str).str.strip()


def _unique(frame, columns, name):
    if frame.duplicated(columns).any():
        bad = frame.loc[frame.duplicated(columns, keep=False), columns].head(3).to_dict("records")
        raise ValueError(f"{name}: duplicate keys {bad}")


def _dates(values, name, allow_missing=False, date_end=True):
    def convert(value):
        if pd.isna(value) or str(value).strip() == "":
            if allow_missing:
                return pd.NaT
            raise ValueError(f"{name}: missing timestamp")
        try:
            stamp = pd.Timestamp(value)
            if pd.isna(stamp):
                raise ValueError("NaT")
            stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
            if date_end and isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
                stamp += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
            return stamp
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name}: invalid timestamp {value!r}") from exc
    return pd.Series([convert(x) for x in values], index=values.index, dtype="datetime64[ns, UTC]")


def _quarter(value):
    if not re.fullmatch(r"\d{4}Q[1-4]", str(value)):
        raise ValueError(f"Invalid calendar quarter {value!r}; expected YYYYQn")
    return pd.Period(str(value), freq="Q-DEC")


def _quarter_start(value):
    return _quarter(value).start_time.tz_localize("UTC")


def _quarter_end(value):
    return _quarter(value).end_time.tz_localize("UTC")


def _numeric(frame, columns, name):
    for col in columns:
        try:
            frame[col] = pd.to_numeric(frame[col].replace("", np.nan), errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name}: nonnumeric {col}") from exc
        if np.isinf(frame[col].to_numpy(dtype=float)).any():
            raise ValueError(f"{name}: infinite {col}")


def _outcomes(frame, name):
    unknown = sorted(set(frame.outcome) - OUTCOMES)
    if unknown:
        raise ValueError(f"{name}: unsupported outcomes {unknown}")


def _keyset(frame):
    return set(frame[KEY].itertuples(index=False, name=None))


def build_outcomes(accounting_path, daily_returns_path, min_return_days=10) -> pd.DataFrame:
   
    if isinstance(min_return_days, bool) or not isinstance(min_return_days, int) or min_return_days < 2:
        raise ValueError("min_return_days must be an integer of at least 2")
    a = _read(accounting_path)
    d = _read(daily_returns_path)
    _require(a, ["firm_id", "quarter", "assets", "net_income", "available_at"], "accounting")
    _require(d, ["firm_id", "date", "ret", "available_at"], "daily_returns")
    _identifiers(a, ["firm_id", "quarter"], "accounting")
    _identifiers(d, ["firm_id", "date"], "daily_returns")
    for q in a.quarter.unique():
        _quarter(q)
    _unique(a, ["firm_id", "quarter"], "accounting")
    _numeric(a, ["assets", "net_income"], "accounting")
    _numeric(d, ["ret"], "daily_returns")
    a["available_at"] = _dates(a.available_at, "accounting.available_at")
    if (a.available_at < a.quarter.map(_quarter_end)).any():
        raise ValueError("accounting: a quarterly outcome is dated as available before its quarter ends")
    d["date"] = _dates(d.date, "daily_returns.date", date_end=False).dt.normalize()
    d["available_at"] = _dates(d.available_at, "daily_returns.available_at")
    _unique(d, ["firm_id", "date"], "daily_returns")
    if (d.available_at < d.date).any():
        raise ValueError("daily_returns: available_at precedes the trading date")
    d["quarter"] = d.date.map(lambda x: str(x.tz_localize(None).to_period("Q-DEC")))

    lookup = {(r.firm_id, r.quarter): r for r in a.itertuples(index=False)}
    rows = []
    for row in a.itertuples(index=False):
        previous = lookup.get((row.firm_id, str(_quarter(row.quarter) - 1)))
        value, reason = np.nan, ""
        available = row.available_at
        if previous is None:
            reason = "missing_adjacent_prior_quarter"
        else:
            available = max(available, previous.available_at)
            average_assets = (row.assets + previous.assets) / 2
            if not np.isfinite(average_assets) or average_assets <= 0:
                reason = "missing_or_nonpositive_average_assets"
            elif not np.isfinite(row.net_income):
                reason = "missing_quarterly_earnings"
            else:
                value = row.net_income / average_assets
        rows.append(dict(firm_id=row.firm_id, target_quarter=row.quarter, outcome="roa",
                         realized_y=value, target_available_at=available, n_daily_returns=np.nan,
                         unavailable_reason=reason))

    for (firm, quarter), group in d.groupby(["firm_id", "quarter"], sort=True):
        valid = group[group.ret.notna()]
        n = len(valid)
        available = max(_quarter_end(quarter), group.available_at.max())
        reason = "" if n >= min_return_days else "insufficient_daily_returns"
        for outcome, value in (("volatility", valid.ret.std(ddof=1)), ("return", valid.ret.mean())):
            rows.append(dict(firm_id=firm, target_quarter=quarter, outcome=outcome,
                             realized_y=float(value) if not reason else np.nan,
                             target_available_at=available, n_daily_returns=n,
                             unavailable_reason=reason))
    columns = ["firm_id", "target_quarter", "outcome", "realized_y", "target_available_at",
               "n_daily_returns", "unavailable_reason"]
    result = pd.DataFrame(rows, columns=columns).sort_values(["target_quarter", "firm_id", "outcome"]).reset_index(drop=True)
    result.attrs["audit"] = {"accounting_rows": len(a), "daily_return_rows": len(d),
                             "missing_daily_returns": int(d.ret.isna().sum()),
                             "outcome_rows": len(result), "unavailable_outcomes": int(result.realized_y.isna().sum()),
                             "min_return_days": min_return_days}
    return result


def prepare_panel(base_path, signals_path, outcomes_path, config) -> pd.DataFrame:
    """Join dated controls/Macro, scores, and the exact next-quarter outcome.

    ``controls_available_at`` must cover every control, including ``lag_y``.
    Macro scores are supplied from the historical archive rather than regenerated
    from an invented prompt. Missing outcomes remain missing and never become
    predictors. Base and signal key sets must agree exactly.
    """
    base, signals, outcomes = _read(base_path), _read(signals_path), _read(outcomes_path)
    base_columns = KEY + ["forecast_origin", "controls_available_at", "macro_score", "macro_available_at",
                          "macro_first_published_at", "macro_last_published_at", "model_revision"] + CONTROLS
    signal_columns = KEY + ["focal_score", "ecosystem_score", "signals_available_at",
                            "first_text_published_at", "last_text_published_at", "model_revision"]
    outcome_columns = ["firm_id", "target_quarter", "outcome", "realized_y", "target_available_at"]
    _require(base, base_columns, "base_panel")
    _require(signals, signal_columns, "signals")
    _require(outcomes, outcome_columns, "outcomes")
    derived = {"ecosystem_score", "signals_available_at", "predictors_available_at",
               "first_text_published_at", "last_text_published_at", "realized_y", "target_available_at"}
    conflicts = sorted(derived.intersection(base.columns))
    if conflicts:
        raise ValueError(f"base_panel contains derived columns that must come from signals/outcomes: {conflicts}")
    for frame, columns, name in ((base, KEY, "base_panel"), (signals, KEY, "signals"),
                                  (outcomes, ["firm_id", "target_quarter", "outcome"], "outcomes")):
        _identifiers(frame, columns, name)
        _unique(frame, columns, name)
        _outcomes(frame, name)
    if base.empty:
        raise ValueError("base_panel is empty")
    for q in set(base.predictor_quarter) | set(signals.predictor_quarter) | set(outcomes.target_quarter):
        _quarter(q)
    missing_signals, extra_signals = _keyset(base) - _keyset(signals), _keyset(signals) - _keyset(base)
    if missing_signals or extra_signals:
        raise ValueError(f"base/signals key mismatch: {len(missing_signals)} missing signals, {len(extra_signals)} extra signals")
    revision = str(config.get("model", {}).get("revision", ""))
    if not revision or "REPLACE" in revision.upper():
        raise ValueError("config.model.revision must identify the frozen checkpoint")
    for frame, name in ((base, "base_panel"), (signals, "signals")):
        if frame.model_revision.isna().any() or not frame.model_revision.astype(str).eq(revision).all():
            raise ValueError(f"{name}: model_revision does not match the configured frozen checkpoint")
    _numeric(base, CONTROLS + ["macro_score"], "base_panel")
    _numeric(signals, ["focal_score", "ecosystem_score"], "signals")
    _numeric(outcomes, ["realized_y"], "outcomes")
    for col in ["forecast_origin", "controls_available_at", "macro_available_at",
                "macro_first_published_at", "macro_last_published_at"]:
        base[col] = _dates(base[col], f"base_panel.{col}", date_end=col != "forecast_origin")
    for col in ["signals_available_at", "first_text_published_at", "last_text_published_at"]:
        signals[col] = _dates(signals[col], f"signals.{col}")
    outcomes["target_available_at"] = _dates(outcomes.target_available_at, "outcomes.target_available_at", allow_missing=True)
    if (outcomes.realized_y.notna() & outcomes.target_available_at.isna()).any():
        raise ValueError("outcomes: a realized value requires target_available_at")
    if (outcomes.target_available_at.notna() &
            (outcomes.target_available_at < outcomes.target_quarter.map(_quarter_end))).any():
        raise ValueError("outcomes: target_available_at precedes the end of the outcome quarter")
    if "focal_score" not in base:
        base["focal_score"] = np.nan
    _numeric(base, ["focal_score"], "base_panel")
    panel = base.merge(signals[signal_columns], on=KEY, how="left", suffixes=("", "_signal"), validate="one_to_one")
    both = panel.focal_score.notna() & panel.focal_score_signal.notna()
    if not np.isclose(panel.loc[both, "focal_score"], panel.loc[both, "focal_score_signal"], rtol=1e-10, atol=1e-12).all():
        raise ValueError("Archived and aggregated focal scores disagree")
    use_archive = panel.focal_score_signal.isna()
    if (use_archive & panel.focal_score.isna()).any():
        raise ValueError("Every row needs an aggregated focal score or a dated archived focal score")
    archived_dates = ["focal_available_at", "focal_first_published_at", "focal_last_published_at"]
    if use_archive.any():
        _require(panel, archived_dates, "archived focal scores")
        for col in archived_dates:
            panel[col] = _dates(panel[col], f"archived focal scores.{col}", allow_missing=True)
            if panel.loc[use_archive, col].isna().any():
                raise ValueError(f"Archived focal scores require {col}")
    else:
        for col in archived_dates:
            panel[col] = pd.NaT
    panel["focal_score"] = panel.focal_score_signal.where(~use_archive, panel.focal_score)
    panel["focal_source"] = np.where(use_archive, "archived", "aggregated")
    for col, source_col in (("focal_available_at", "signals_available_at"),
                            ("focal_first_published_at", "first_text_published_at"),
                            ("focal_last_published_at", "last_text_published_at")):
        panel[col] = panel[col].where(use_archive, panel[source_col])
        panel[col] = _dates(panel[col], col)

    expected_target = panel.predictor_quarter.map(lambda q: str(_quarter(q) + 1))
    if "target_quarter" in panel and not panel.target_quarter.astype(str).eq(expected_target).all():
        raise ValueError("target_quarter must be exactly predictor_quarter + 1")
    panel["target_quarter"] = expected_target
    starts = panel.predictor_quarter.map(_quarter_start)
    ends = panel.predictor_quarter.map(_quarter_end)
    next_starts = panel.target_quarter.map(_quarter_start)
    if ((panel.forecast_origin > next_starts) | (panel.forecast_origin < ends.dt.normalize())).any():
        raise ValueError("forecast_origin must be at quarter-end and no later than the next quarter starts")
    if panel.groupby(["predictor_quarter", "outcome"]).forecast_origin.nunique().gt(1).any():
        raise ValueError("Use one forecast_origin per predictor quarter and outcome")
    for first, last, available in (("macro_first_published_at", "macro_last_published_at", "macro_available_at"),
                                   ("first_text_published_at", "last_text_published_at", "signals_available_at"),
                                   ("focal_first_published_at", "focal_last_published_at", "focal_available_at")):
        if ((panel[first] < starts) | (panel[last] > ends) | (panel[first] > panel[last])).any():
            raise ValueError(f"{first}/{last}: disclosures must be in the predictor quarter")
        if (panel[available] < panel[last]).any():
            raise ValueError(f"{available} cannot precede the latest constituent disclosure")
    available_columns = ["controls_available_at", "macro_available_at", "signals_available_at", "focal_available_at"]
    panel["predictors_available_at"] = panel[available_columns].max(axis=1)
    if (panel.predictors_available_at > panel.forecast_origin).any():
        raise ValueError("Predictors were not publicly available by forecast_origin")
    panel["first_text_published_at"] = panel[["first_text_published_at", "macro_first_published_at", "focal_first_published_at"]].min(axis=1)
    panel["last_text_published_at"] = panel[["last_text_published_at", "macro_last_published_at", "focal_last_published_at"]].max(axis=1)
    panel = panel.drop(columns=["focal_score_signal", "model_revision_signal"])
    # Exact keyed merge: a missing quarter is never replaced by the next observed row.
    panel = panel.merge(outcomes[outcome_columns], on=["firm_id", "target_quarter", "outcome"],
                        how="left", validate="one_to_one")
    panel = panel.sort_values(["predictor_quarter", "outcome", "firm_id"]).reset_index(drop=True)
    panel.attrs["audit"] = {"base_rows": len(base), "signal_rows": len(signals), "panel_rows": len(panel),
                            "archived_focal_rows": int(use_archive.sum()),
                            "missing_realized_outcomes": int(panel.realized_y.isna().sum()),
                            "model_revision": revision}
    return panel


def make_jobs(base_path, relationships_path, documents_path, firms_path, focal_prompts_path=None) -> pd.DataFrame:
    """Match disclosure dates to dated links for each base-panel forecast.

    Omit ``focal_prompts_path`` when using archived focal scores. If supplied,
    prompt_path is the actual historical, fully substituted focal instruction;
    it is passed through for the scorer and is never fabricated here.
    """
    base, links, docs, firms = map(_read, (base_path, relationships_path, documents_path, firms_path))
    _require(base, KEY + ["forecast_origin"], "base_panel")
    _require(links, ["firm_id", "source_id", "predictor_quarter", "role", "known_at"], "relationships")
    _require(docs, ["doc_id", "source_id", "published_at", "doc_type", "text_path"], "documents")
    _require(firms, ["firm_id", "firm_name"], "firms")
    _identifiers(base, KEY, "base_panel")
    _unique(base, KEY, "base_panel")
    _outcomes(base, "base_panel")
    _identifiers(links, ["firm_id", "source_id", "predictor_quarter", "role"], "relationships")
    _unique(links, ["firm_id", "source_id", "predictor_quarter", "role"], "relationships")
    if links.duplicated(["firm_id", "source_id", "predictor_quarter"]).any():
        raise ValueError("relationships: multiple roles for one pair-quarter require an explicit upstream role mapping; do not count the same disclosure twice")
    _identifiers(docs, ["doc_id", "source_id", "doc_type", "text_path"], "documents")
    _unique(docs, ["doc_id"], "documents")
    _identifiers(firms, ["firm_id", "firm_name"], "firms")
    _unique(firms, ["firm_id"], "firms")
    if base.empty:
        raise ValueError("base_panel is empty")
    if not set(links.role).issubset({"supplier", "customer", "competitor"}):
        raise ValueError("relationships: expected supplier, customer, or competitor roles")
    if links.firm_id.eq(links.source_id).any():
        raise ValueError("relationships: focal firms cannot be their own ecosystem source")
    for q in set(base.predictor_quarter) | set(links.predictor_quarter):
        _quarter(q)
    base["forecast_origin"] = _dates(base.forecast_origin, "base_panel.forecast_origin", date_end=False)
    if base.groupby("predictor_quarter").forecast_origin.nunique().gt(1).any():
        raise ValueError("make_jobs requires one forecast_origin for all firms/outcomes in a predictor quarter")
    links["known_at"] = _dates(links.known_at, "relationships.known_at")
    docs["published_at"] = _dates(docs.published_at, "documents.published_at")
    docs["predictor_quarter"] = docs.published_at.map(lambda d: str(d.tz_localize(None).to_period("Q-DEC")))
    prompts = None
    if focal_prompts_path is not None:
        prompts = _read(focal_prompts_path)
        _identifiers(prompts, KEY + ["prompt_path"], "focal_prompts")
        _unique(prompts, KEY, "focal_prompts")
        if _keyset(prompts) - _keyset(base):
            raise ValueError("focal_prompts contains keys absent from base_panel")
    name_map = firms.set_index("firm_id").firm_name.to_dict()
    prompt_map = {} if prompts is None else {tuple(r[k] for k in KEY): r.prompt_path for _, r in prompts.iterrows()}
    doc_groups = {(source, q): group for (source, q), group in docs.groupby(["source_id", "predictor_quarter"], sort=False)}
    link_groups = {(firm, q): group for (firm, q), group in links.groupby(["firm_id", "predictor_quarter"], sort=False)}
    rows, late_links, late_docs = [], set(), set()

    def append(base_row, doc, scope, role, known_at, prompt_path=""):
        for firm in (base_row.firm_id, doc.source_id):
            if firm not in name_map:
                raise ValueError(f"firms: missing name for identifier {firm!r}")
        identity = [base_row.firm_id, doc.source_id, doc.doc_id, base_row.predictor_quarter,
                    scope, role, base_row.outcome]
        assessment_id = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
        rows.append(dict(assessment_id=assessment_id, doc_id=doc.doc_id, firm_id=base_row.firm_id,
                         source_id=doc.source_id, focal_name=name_map[base_row.firm_id],
                         source_name=name_map[doc.source_id], predictor_quarter=base_row.predictor_quarter,
                         scope=scope, role=role, outcome=base_row.outcome, published_at=doc.published_at,
                         relationship_available_at=known_at, doc_type=doc.doc_type,
                         text_path=doc.text_path, prompt_path=prompt_path))

    for row in base.itertuples(index=False):
        if row.firm_id not in name_map:
            raise ValueError(f"firms: missing focal firm name for {row.firm_id!r}")
        q_start, q_end = _quarter_start(row.predictor_quarter), _quarter_end(row.predictor_quarter)
        if row.forecast_origin < q_end.normalize() or row.forecast_origin > (q_end + pd.Timedelta(nanoseconds=1)):
            raise ValueError("forecast_origin must be at quarter-end and no later than the next quarter starts")
        count = 0
        for link in link_groups.get((row.firm_id, row.predictor_quarter), pd.DataFrame()).itertuples(index=False):
            if link.known_at > row.forecast_origin:
                late_links.add((link.firm_id, link.source_id, link.predictor_quarter, link.role))
                continue
            for doc in doc_groups.get((link.source_id, row.predictor_quarter), pd.DataFrame()).itertuples(index=False):
                if doc.published_at > row.forecast_origin:
                    late_docs.add(doc.doc_id)
                    continue
                append(row, doc, "ecosystem", link.role, link.known_at)
                count += 1
        if count == 0:
            raise ValueError(f"No eligible ecosystem disclosures for {(row.firm_id, row.predictor_quarter, row.outcome)}")
        prompt = prompt_map.get((row.firm_id, row.predictor_quarter, row.outcome))
        if prompt:
            count_focal = 0
            for doc in doc_groups.get((row.firm_id, row.predictor_quarter), pd.DataFrame()).itertuples(index=False):
                if doc.published_at > row.forecast_origin:
                    late_docs.add(doc.doc_id)
                    continue
                append(row, doc, "focal", "self", doc.published_at, prompt)
                count_focal += 1
            if count_focal == 0:
                raise ValueError(f"A focal prompt was supplied but no eligible own disclosure exists for {(row.firm_id, row.predictor_quarter, row.outcome)}")
    result = pd.DataFrame(rows).sort_values(["predictor_quarter", "firm_id", "outcome", "scope", "doc_id", "role"]).reset_index(drop=True)
    _unique(result, ["assessment_id"], "scoring jobs")
    result.attrs["audit"] = {"jobs": len(result), "base_forecasts": len(base),
                            "late_relationships_excluded": len(late_links),
                            "late_documents_excluded": len(late_docs),
                            "focal_jobs": int(result.scope.eq("focal").sum()),
                            "ecosystem_jobs": int(result.scope.eq("ecosystem").sum())}
    return result
