"""Export computed estimates and provenance without filling in reference numbers."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"roa": "ROA", "volatility": "Volatility", "return": "Return"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    # Preserve source identifiers such as Compustat gvkeys with leading zeros.
    frame = pd.read_csv(path, dtype={
        "firm_id": str, "source_id": str, "doc_id": str,
        "assessment_id": str, "model_revision": str,
    })
    return frame


def save_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.17g")
    return path


def fresh_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output directory is not empty: {path}. Choose a new run directory to preserve earlier results.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def manifest(out, config, inputs, stage):
    out = Path(out)
    source_paths = sorted(list((ROOT / "table8").glob("*.py"))
                          + list((ROOT / "prompts").glob("*.txt"))
                          + [ROOT / "run.py", ROOT / "requirements.txt"])
    record = {
        "package_version": __version__,
        "stage": stage,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_kind": config.get("data_kind", "research"),
        "config": config,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__},
        "inputs": [{"path": str(Path(p).resolve()), "sha256": sha256(p)} for p in inputs],
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_paths},
        "output_sha256": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "run_manifest.json"},
    }
    (out / "run_manifest.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def table_markdown(windows, config, include_combined=False):
    rows = windows if include_combined else windows[windows.window_id != "all_post_cutoff"]
    lines = ["| Evaluation window | Quarters | ROA | Volatility | Return |",
             "|---|---:|---:|---:|---:|"]
    for window in rows.window_id.drop_duplicates():
        group = rows[rows.window_id == window]
        if group.outcome.duplicated().any():
            raise ValueError("Duplicate window/outcome results")
        first = group.iloc[0]
        values = group.set_index("outcome").delta_ecosystem.to_dict()
        cells = [f"{float(values[k]):.3f}" if k in values else "Not evaluated" for k in NAMES]
        label = str(first["label"]).replace("|", "\\|")
        lines.append(f"| {label} | {int(first.n_quarters)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _tex(text):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}
    return "".join(replacements.get(c, c) for c in str(text))


def export_results(out, quarterly, windows, config):
    out = Path(out)
    kind = config.get("data_kind", "research")
    quarterly = quarterly.assign(data_kind=kind)
    windows = windows.assign(data_kind=kind)
    save_csv(quarterly, out / "quarterly_oos.csv")
    save_csv(windows, out / "window_results.csv")
    selected = windows[windows.window_id != "all_post_cutoff"]
    wide = selected.pivot(index=["window_id", "label", "n_quarters"], columns="outcome", values="delta_ecosystem").reset_index()
    order = {w["id"]: i for i, w in enumerate(config["windows"])}
    wide["_order"] = wide.window_id.map(order)
    wide = wide.sort_values("_order").drop(columns="_order")
    save_csv(wide, out / "table8_postcutoff.csv")
    status = "SYNTHETIC SOFTWARE CHECK; NOT RESEARCH RESULTS" if kind == "synthetic" else "Computed from supplied research inputs"
    md = (f"# Table 8, Panel B: post-cutoff evaluation\n\n{status}.\n\n"
          f"Outcome-quarter windows; data available as of {config['data_as_of']}.\n\n"
          if config["forecast"]["window_basis"] == "target_quarter" else
          f"# Table 8, Panel B: evaluation\n\n{status}.\n\nPredictor-quarter windows (nondefault convention).\n\n")
    md += table_markdown(windows, config) + "\n\n"
    md += ("Entries are the mean of quarterly combined-minus-focal cross-sectional OOS R-squared. "
           "Outcome and prediction means are removed separately on the same firms. "
           "The combined six-quarter diagnostic is recorded in window_results.csv; no trend test is inferred from these two windows.\n")
    (out / "table8_postcutoff.md").write_text(md, encoding="utf-8")
    tex = ["% " + status, "% Generated from computed results; requires booktabs.",
           r"\begin{tabular}{lrrrr}", r"\toprule",
           r"Evaluation window & Quarters & ROA & Volatility & Return \\", r"\midrule"]
    for row in wide.to_dict("records"):
        cells = [f"{float(row[k]):.3f}" if k in row and pd.notna(row[k]) else "---" for k in NAMES]
        tex.append(_tex(row["label"]) + f" & {int(row['n_quarters'])} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "table8_postcutoff.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    # Reference values enter only after all forecasts and metrics were computed.
    reference_path = ROOT / "reported" / "table8_panel_b_postcutoff.csv"
    if kind == "research" and reference_path.exists() and config["forecast"]["window_basis"] == "target_quarter":
        reference = pd.read_csv(reference_path)
        comparison = selected.merge(reference[["window_id", "start", "end", "outcome", "reported_delta_ecosystem"]],
                                    on=["window_id", "start", "end", "outcome"], how="left", validate="one_to_one")
        comparison["difference_from_reported"] = comparison.delta_ecosystem - comparison.reported_delta_ecosystem
        comparison["within_paper_rounding"] = np.where(comparison.reported_delta_ecosystem.notna(),
            np.abs(comparison.difference_from_reported) < 0.0005 + 1e-12, None)
        save_csv(comparison, out / "comparison_to_reported.csv")


def update_readme(results_dir, readme_path):
    """Update only the designated computed-results block from a verified run."""
    root = Path(results_dir)
    record = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    path = root / "window_results.csv"
    expected = record.get("output_sha256", {}).get(path.name)
    if expected is None or sha256(path) != expected:
        raise ValueError("window_results.csv does not match the completed run manifest")
    if record.get("data_kind") != "research":
        raise ValueError("Synthetic checks cannot update the research-results block in README.md")
    windows = read_csv(path)
    config = record["config"]
    if config["forecast"]["window_basis"] != "target_quarter":
        raise ValueError("README uses the confirmed outcome-quarter convention")
    if windows["data_kind"].ne("research").any():
        raise ValueError("Results are not labelled research")
    readme = Path(readme_path)
    text = readme.read_text(encoding="utf-8")
    begin, end = "<!-- COMPUTED_RESULTS_START -->", "<!-- COMPUTED_RESULTS_END -->"
    if text.count(begin) != 1 or text.count(end) != 1 or text.index(begin) >= text.index(end):
        raise ValueError("README must contain one ordered pair of computed-results markers")
    block = (f"\n\nComputed {record['generated_at_utc']} using data as of {config['data_as_of']}.\n\n"
             + table_markdown(windows, config) + "\n\n")
    replacement = text[:text.index(begin) + len(begin)] + block + text[text.index(end):]
    readme.write_text(replacement, encoding="utf-8")
