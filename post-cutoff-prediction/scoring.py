
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pandas as pd


RENDERER_VERSION = "appendix-b-append-document-v1"
DOCUMENT_START = "\n\n--- BEGIN DISCLOSURE TEXT ---\n"
DOCUMENT_END = "\n--- END DISCLOSURE TEXT ---"
PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
OUTCOMES = {"roa": "ROA", "volatility": "Risk", "return": "Returns"}
ROLES = {"supplier", "customer", "competitor"}
JOB_COLUMNS = (
    "assessment_id", "doc_id", "firm_id", "source_id", "focal_name",
    "source_name", "predictor_quarter", "scope", "role", "outcome",
    "published_at", "relationship_available_at", "doc_type", "text_path",
)
IDENTITY_COLUMNS = ("doc_id", "firm_id", "source_id", "predictor_quarter", "outcome")
ALLOWED_INFERENCE = {"temperature", "top_p", "seed", "max_tokens", "reasoning_effort"}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def _date(value: Any, name: str) -> pd.Timestamp:
    raw = str(value).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ][0-9:.]+(?:Z|[+-]\d{2}:?\d{2})?)?", raw):
        raise ValueError(f"{name} must be an ISO date/timestamp, received {value!r}")
    try:
        timestamp = pd.to_datetime(raw, utc=True, errors="raise")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid {name}: {value!r}") from exc
    if pd.isna(timestamp):
        raise ValueError(f"Missing {name}")
    # A date-only observation is available by the end of that day, not an
    # unobserved intraday instant. Config date bounds use the same convention.
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        timestamp = timestamp + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return timestamp


def _quarter(value: Any) -> pd.Period:
    raw = str(value).strip()
    if not re.fullmatch(r"\d{4}Q[1-4]", raw):
        raise ValueError(f"predictor_quarter must have form YYYYQn: {value!r}")
    return pd.Period(raw, freq="Q-DEC")


def _is_placeholder(value: Any) -> bool:
    lower = str(value or "").strip().lower()
    return (not lower or lower in {"main", "latest", "head", "none", "null", "unknown", "tbd", "n/a", "unpinned"}
            or any(term in lower for term in ("replace", "placeholder", "your_", "todo", "<", ">")))


def _model_spec(config: dict, *, dry_run: bool = False) -> dict:
    model = dict(config.get("model", {}))
    if not str(model.get("name", "")).strip():
        raise ValueError("config.model.name is required")
    if not dry_run and _is_placeholder(model.get("revision")):
        raise ValueError("Pin config.model.revision to the actual frozen checkpoint revision before scoring")
    cutoff = _date(model.get("knowledge_cutoff", ""), "model.knowledge_cutoff")
    as_of = _date(config.get("data_as_of", ""), "data_as_of")
    if cutoff > as_of:
        raise ValueError("model.knowledge_cutoff cannot be after data_as_of")
    inference = dict(model.get("inference", {}))
    unknown = set(inference) - ALLOWED_INFERENCE
    if unknown:
        raise ValueError(f"Unsupported inference options: {sorted(unknown)}")
    inference.setdefault("temperature", 0)
    inference.setdefault("top_p", 1)
    inference.setdefault("seed", 42)
    inference.setdefault("max_tokens", 2048)
    inference.setdefault("reasoning_effort", "medium")
    for key in ("temperature", "top_p"):
        value = inference[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"inference.{key} must be a finite number")
    if inference["temperature"] < 0 or not 0 < inference["top_p"] <= 1:
        raise ValueError("temperature must be nonnegative and top_p in (0,1]")
    for key in ("seed", "max_tokens"):
        if type(inference[key]) is not int:
            raise ValueError(f"inference.{key} must be an integer")
    if inference["max_tokens"] <= 0:
        raise ValueError("max_tokens must be positive")
    if inference["reasoning_effort"] not in {"low", "medium", "high"}:
        raise ValueError("reasoning_effort must be low, medium, or high")
    base_url = str(model.get("base_url", "http://127.0.0.1:8000/v1")).rstrip("/")
    parts = urlsplit(base_url)
    if (parts.scheme not in {"http", "https"} or not parts.hostname or
            parts.username or parts.password or parts.query or parts.fragment):
        raise ValueError("model.base_url must be an HTTP(S) URL without credentials, query, or fragment")
    return {**model, "revision": str(model.get("revision", "UNPINNED")),
            "base_url": base_url, "inference": inference,
            "knowledge_cutoff": cutoff.isoformat(), "data_as_of": as_of}


def _protocol_hash(model: dict) -> str:
    """Fingerprint the common frozen measurement protocol, not a single job."""
    identity = {"model": model["name"], "model_revision": model["revision"],
                "knowledge_cutoff": model["knowledge_cutoff"],
                "base_url": model["base_url"], "inference": model["inference"],
                "renderer": RENDERER_VERSION,
                "ecosystem_template_sha256": _sha((PROMPTS / "ecosystem_impact.txt").read_bytes()),
                "strength_template_sha256": _sha((PROMPTS / "relation_strength.txt").read_bytes())}
    return _sha(_canonical_json(identity))


def _contained_file(root: Path, value: Any, name: str) -> Path:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError(f"Missing {name}")
    candidate = (root / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{name} must remain within text_root: {raw!r}") from exc
    if not candidate.is_file():
        raise ValueError(f"{name} does not identify a file: {raw!r}")
    return candidate


def _read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), None)
    if header is None or len(header) != len(set(header)):
        raise ValueError("CSV has an empty or duplicate column header")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _validate_job_rows(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    missing = set(JOB_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing job columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("No assessment rows supplied")
    result = frame.copy()
    if "prompt_path" not in result:
        result["prompt_path"] = ""
    as_of = _date(config.get("data_as_of", ""), "data_as_of")
    required_nonempty = set(JOB_COLUMNS) - {"role", "relationship_available_at"}
    for col in required_nonempty:
        if result[col].map(lambda x: not str(x).strip()).any():
            raise ValueError(f"Missing {col} in assessment rows")
    if result["assessment_id"].duplicated().any():
        raise ValueError("Duplicate assessment_id; each assessment must occur once")
    result["scope"] = result["scope"].str.strip().str.lower()
    result["role"] = result["role"].str.strip().str.lower()
    result["outcome"] = result["outcome"].str.strip().str.lower()
    if not result["scope"].isin(["focal", "ecosystem"]).all():
        raise ValueError("Scopes must be focal or ecosystem; Macro scores are supplied in the base panel")
    if not result["outcome"].isin(OUTCOMES).all():
        raise ValueError("Outcomes must be roa, volatility, or return")
    if result.duplicated(list(IDENTITY_COLUMNS)).any():
        raise ValueError("Duplicate document/pair/quarter/outcome assessment would double-count a document")
    normalized_pub, normalized_rel = [], []
    for row in result.to_dict("records"):
        quarter = _quarter(row["predictor_quarter"])
        start = quarter.start_time.tz_localize("UTC")
        end = quarter.end_time.tz_localize("UTC")
        published = _date(row["published_at"], "published_at")
        if not start <= published <= end:
            raise ValueError(f"{row['assessment_id']}: disclosure date is outside predictor_quarter")
        if published > as_of:
            raise ValueError(f"{row['assessment_id']}: disclosure is after data_as_of")
        normalized_pub.append(published.isoformat())
        if row["scope"] == "ecosystem":
            if row["firm_id"] == row["source_id"]:
                raise ValueError("A focal firm's own disclosure cannot enter its ecosystem")
            if row["role"] not in ROLES:
                raise ValueError("Ecosystem role must be supplier, customer, or competitor")
            relation = _date(row["relationship_available_at"], "relationship_available_at")
            if relation > min(end, as_of):
                raise ValueError(f"{row['assessment_id']}: relationship was unavailable at forecast formation")
            normalized_rel.append(relation.isoformat())
        else:
            if row["firm_id"] != row["source_id"]:
                raise ValueError("Focal scope requires source_id == firm_id")
            if row["role"] not in {"", "self", "focal"}:
                raise ValueError("Focal scope role must be blank, self, or focal")
            if row["relationship_available_at"]:
                relation = _date(row["relationship_available_at"], "relationship_available_at")
                if relation > min(end, as_of):
                    raise ValueError("Focal metadata timestamp is after formation")
            normalized_rel.append("")
    result["published_at"] = normalized_pub
    result["relationship_available_at"] = normalized_rel
    # A shared document must have the same author and publication date everywhere.
    for doc_id, group in result.groupby("doc_id", sort=False):
        for col in ("source_id", "published_at"):
            if group[col].nunique(dropna=False) != 1:
                raise ValueError(f"Conflicting {col} metadata for doc_id {doc_id!r}")
    # One frozen strength request for a pair/quarter/role requires consistent names.
    eco = result[result["scope"] == "ecosystem"]
    for key, group in eco.groupby(["firm_id", "source_id", "predictor_quarter", "role"], sort=False):
        if any(group[col].nunique(dropna=False) != 1 for col in ("focal_name", "source_name")):
            raise ValueError(f"Conflicting company names for relation group {key!r}")
    return result


def render_impact_prompt(job: dict, document: str, focal_instructions: str | None = None) -> str:
    """Render one impact prompt; never infer the absent historical focal prompt."""
    if job["scope"] == "ecosystem":
        template = (PROMPTS / "ecosystem_impact.txt").read_text(encoding="utf-8").strip()
        replacements = {
            "{source_company}": job["focal_name"],
            "{target_company}": job["source_name"],
            "{rel_type}": job["role"], "{text_type}": job["doc_type"],
            "{ROA/Risk/Returns}": OUTCOMES[job["outcome"]],
        }
        for key, value in replacements.items():
            template = template.replace(key, str(value))
    elif job["scope"] == "focal":
        if not focal_instructions or not focal_instructions.strip():
            raise ValueError("Focal jobs require the actual fully rendered instruction block via prompt_path")
        template = focal_instructions.strip()
    else:
        raise ValueError("Unsupported assessment scope")
    return template + DOCUMENT_START + document + DOCUMENT_END


def render_strength_prompt(job: dict) -> str:
    quarter = _quarter(job["predictor_quarter"])
    template = (PROMPTS / "relation_strength.txt").read_text(encoding="utf-8").strip()
    replacements = {
        "{source_company}": job["focal_name"], "{target_company}": job["source_name"],
        "{year}": str(quarter.year), "{quarter}": f"Q{quarter.quarter}",
        "{rel_type}": job["role"],
    }
    for key, value in replacements.items():
        template = template.replace(key, str(value))
    return template


def make_request(prompt: str, model: dict, *, kind: str, evidence: dict) -> tuple[str, dict]:
    """Return an exact cache identity and the provenance record sent to inference."""
    body = {"model": model["name"], "messages": [{"role": "user", "content": prompt}],
            **model["inference"]}
    record = {"kind": kind, "model": model["name"], "model_revision": model["revision"],
              "knowledge_cutoff": model["knowledge_cutoff"],
              "base_url": model["base_url"], "renderer": RENDERER_VERSION,
              "prompt_hash": _sha(prompt), "evidence": evidence, "request": body}
    request_hash = _sha(_canonical_json(record))
    return request_hash, {**record, "request_hash": request_hash}


def parse_model_response(response: dict, key: str) -> dict:
    """Accept JSON only; reject truncation, booleans, fractional scores and repairs."""
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected exactly one completed chat-completion choice")
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        raise ValueError(f"Inference did not finish normally: {choice.get('finish_reason')!r}")
    message = choice.get("message", {})
    if message.get("tool_calls") or not isinstance(message.get("content"), str):
        raise ValueError("Expected a text-only JSON completion")
    def reject_constant(value: str) -> None:
        raise ValueError(f"Nonstandard JSON constant {value}")
    def unique_object(pairs: list) -> dict:
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError(f"Duplicate JSON key {name!r}")
            result[name] = value
        return result
    try:
        parsed = json.loads(message["content"], parse_constant=reject_constant, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Completion is not a plain valid JSON object; no repair is applied") from exc
    if not isinstance(parsed, dict) or set(parsed) != {key, "Explanation"}:
        raise ValueError(f"Completion must contain exactly {key!r} and 'Explanation'")
    if type(parsed[key]) is not int or not 1 <= parsed[key] <= 5:
        raise ValueError(f"{key} must be a JSON integer from 1 to 5")
    if not isinstance(parsed["Explanation"], str) or not parsed["Explanation"].strip():
        raise ValueError("Explanation must be a nonempty string")
    return parsed


def _cache_load(path: Path) -> dict[str, dict]:
    completed: dict[str, dict] = {}
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed cache JSON on line {lineno}; inspect before resuming") from exc
            if record.get("status") == "completed":
                request_hash = record.get("request_hash")
                if not request_hash:
                    raise ValueError(f"Cache line {lineno} has no request_hash")
                identity = {k: record[k] for k in (
                    "kind", "model", "model_revision", "knowledge_cutoff", "base_url",
                    "renderer", "prompt_hash", "evidence", "request")}
                if _sha(_canonical_json(identity)) != request_hash:
                    raise ValueError(f"Cache identity mismatch on line {lineno}")
                key = "Score" if record["kind"] == "impact" else "Strength"
                parsed = parse_model_response(record["response"], key)
                if parsed != record.get("parsed"):
                    raise ValueError(f"Cache completion mismatch on line {lineno}")
                if request_hash in completed and completed[request_hash]["parsed"] != parsed:
                    raise ValueError("Conflicting completed responses for the same cache key")
                completed[request_hash] = record
            elif record.get("status") != "failed":
                raise ValueError(f"Unsupported cache status on line {lineno}")
    return completed


def _append_cache(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(_canonical_json(record) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _http_completion(model: dict, body: dict) -> dict:
    env_name = str(model.get("api_key_env", "LLM_API_KEY"))
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env_name):
        raise ValueError("api_key_env must be an environment variable name, not a secret")
    key = os.environ.get(env_name, "")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    host = urlsplit(model["base_url"]).hostname
    if not key and host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError(f"Set {env_name} before using a nonlocal inference endpoint")
    timeout = model.get("timeout_seconds", 300)
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("model.timeout_seconds must be positive")
    request = Request(model["base_url"] + "/chat/completions",
                      data=_canonical_json(body).encode("utf-8"), headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
    except HTTPError as exc:
        raise RuntimeError(f"Inference HTTP {exc.code}; no automatic retry or fallback was applied") from exc
    except URLError as exc:
        raise RuntimeError("Inference endpoint unavailable; no automatic retry or fallback was applied") from exc
    try:
        result = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError("Endpoint returned invalid JSON") from exc
    if not isinstance(result, dict):
        raise ValueError("Endpoint response must be a JSON object")
    return result


def _infer(request_hash: str, record: dict, model: dict, cache: dict,
           cache_path: Path, counts: dict) -> dict:
    if request_hash in cache:
        counts["cache_hits"] += 1
        return cache[request_hash]["parsed"]
    response = None
    try:
        response = _http_completion(model, record["request"])
        parsed = parse_model_response(response, "Score" if record["kind"] == "impact" else "Strength")
    except Exception as exc:
        failed = {**record, "status": "failed", "completed_at": pd.Timestamp.now(tz="UTC").isoformat(),
                  "error_type": type(exc).__name__, "error": str(exc), "response": response}
        _append_cache(cache_path, failed)
        raise RuntimeError(f"Inference failed for request {request_hash}; recorded in cache, run stopped") from exc
    completed = {**record, "status": "completed", "completed_at": pd.Timestamp.now(tz="UTC").isoformat(),
                 "response": response, "parsed": parsed}
    _append_cache(cache_path, completed)
    cache[request_hash] = completed
    counts["new_requests"] += 1
    return parsed


def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    if path.suffix.lower() != ".csv":
        raise ValueError("Scores/plan output must have a .csv extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def score_jobs(jobs_path: str | Path, out_path: str | Path, cache_path: str | Path,
               config: dict, text_root: str | Path, *, dry_run: bool = False) -> dict:
    """Score a CSV of focal/ecosystem document jobs, or write a no-network plan.

    Actual outputs are CSVs; cache entries are JSONL. Dry-run writes a request-plan
    CSV, not valid scores. Each failure is recorded and stops the run. Re-running
    reuses only exact matching completed requests. No API call occurs in dry-run.
    """
    model = _model_spec(config, dry_run=dry_run)
    protocol_hash = _protocol_hash(model)
    jobs = _validate_job_rows(_read_csv(jobs_path), config)
    root = Path(text_root).resolve()
    if not root.is_dir():
        raise ValueError("text_root must be an existing directory")
    cache_path, out_path = Path(cache_path), Path(out_path)
    if out_path.suffix.lower() != ".csv":
        raise ValueError("out_path must be a .csv file")
    if cache_path.resolve() in {out_path.resolve(), Path(jobs_path).resolve()}:
        raise ValueError("Cache, input jobs, and output scores must use distinct files")
    if out_path.resolve() == Path(jobs_path).resolve():
        raise ValueError("Output must not overwrite input jobs")
    max_chars = config.get("scoring", {}).get("max_document_chars")
    if max_chars is not None and (type(max_chars) is not int or max_chars <= 0):
        raise ValueError("scoring.max_document_chars must be a positive integer")
    prepared, doc_hashes = [], {}
    # Validate every job and read every evidence file before making any calls.
    for job in jobs.to_dict("records"):
        text_path = _contained_file(root, job["text_path"], "text_path")
        document_bytes = text_path.read_bytes()
        document = document_bytes.decode("utf-8")
        if not document.strip():
            raise ValueError(f"{job['assessment_id']}: document text is empty")
        if max_chars is not None and len(document) > max_chars:
            raise ValueError(f"{job['assessment_id']}: document exceeds max_document_chars; no truncation applied")
        digest = _sha(document_bytes)
        if job["doc_id"] in doc_hashes and doc_hashes[job["doc_id"]] != digest:
            raise ValueError(f"Conflicting text contents for doc_id {job['doc_id']!r}")
        doc_hashes[job["doc_id"]] = digest
        focal_instructions = None
        if job["scope"] == "focal":
            instruction_path = _contained_file(root, job["prompt_path"], "prompt_path")
            focal_instructions = instruction_path.read_text(encoding="utf-8")
        elif str(job["prompt_path"]).strip():
            raise ValueError("Ecosystem jobs use the published template; prompt_path overrides are not supported")
        prompt = render_impact_prompt(job, document, focal_instructions)
        evidence = {"document_sha256": digest, "doc_id": job["doc_id"],
                    "firm_id": job["firm_id"], "source_id": job["source_id"],
                    "predictor_quarter": job["predictor_quarter"], "scope": job["scope"],
                    "role": job["role"], "outcome": job["outcome"],
                    "published_at": job["published_at"],
                    "relationship_available_at": job["relationship_available_at"]}
        request_hash, request = make_request(prompt, model, kind="impact", evidence=evidence)
        prepared.append({"job": job, "document_sha256": digest, "request_hash": request_hash,
                         "request": request, "strength_key": None})
    strength_requests = {}
    for key, group in jobs[jobs["scope"] == "ecosystem"].groupby(
            ["firm_id", "source_id", "predictor_quarter", "role"], sort=True):
        job = group.iloc[0].to_dict()
        # This prompt has no document text. The earliest recorded relationship
        # observation is provenance, not additional information in the request.
        evidence = {"firm_id": key[0], "source_id": key[1], "predictor_quarter": key[2],
                    "role": key[3], "relationship_available_at": min(group["relationship_available_at"])}
        request_hash, request = make_request(render_strength_prompt(job), model,
                                             kind="strength", evidence=evidence)
        strength_requests[key] = (request_hash, request)
    counts = {"mode": "dry_run" if dry_run else "scored", "assessments": len(prepared),
              "distinct_strength_requests": len(strength_requests),
              "planned_requests": len(prepared) + len(strength_requests), "new_requests": 0,
              "cache_hits": 0, "model_revision_pinned": not _is_placeholder(model["revision"]),
              "output": str(out_path)}
    if dry_run:
        plan = []
        for item in prepared:
            plan.append({"assessment_id": item["job"]["assessment_id"], "status": "dry_run",
                         **{k: item["request"][k] for k in ("kind", "model", "model_revision", "request_hash", "prompt_hash")},
                         "document_sha256": item["document_sha256"],
                         "request_json": _canonical_json(item["request"]["request"])})
        for request_hash, request in strength_requests.values():
            plan.append({"assessment_id": "", "status": "dry_run",
                         **{k: request[k] for k in ("kind", "model", "model_revision", "request_hash", "prompt_hash")},
                         "document_sha256": "", "request_json": _canonical_json(request["request"])})
        _write_csv_atomic(pd.DataFrame(plan), out_path)
        return counts
    cache = _cache_load(cache_path)
    strengths = {}
    for key, (request_hash, request) in strength_requests.items():
        strengths[key] = _infer(request_hash, request, model, cache, cache_path, counts)
    records = []
    for item in prepared:
        job = item["job"]
        impact = _infer(item["request_hash"], item["request"], model, cache, cache_path, counts)
        strength, strength_explanation, strength_hash = None, "", ""
        if job["scope"] == "ecosystem":
            key = (job["firm_id"], job["source_id"], job["predictor_quarter"], job["role"])
            strength = strengths[key]["Strength"]
            strength_explanation = strengths[key]["Explanation"]
            strength_hash = strength_requests[key][0]
        records.append({**job, "status": "completed", "impact": impact["Score"],
                        "strength": strength, "model": model["name"], "model_revision": model["revision"],
                        "prompt_hash": item["request"]["prompt_hash"],
                        "document_sha256": item["document_sha256"], "request_hash": item["request_hash"],
                        "strength_request_hash": strength_hash, "impact_explanation": impact["Explanation"],
                        "strength_explanation": strength_explanation, "renderer": RENDERER_VERSION,
                        "protocol_hash": protocol_hash})
    _write_csv_atomic(pd.DataFrame(records), out_path)
    return counts


def _csv_score(value: Any, name: str) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[1-5](?:\.0+)?", str(value).strip()):
        raise ValueError(f"{name} must be an integer score from 1 to 5")
    return int(float(value))


def aggregate_scores(scores_path: str | Path, config: dict) -> pd.DataFrame:
    """Aggregate exact document assessments: mean F and strength-weighted E.

    Macro is intentionally not constructed here: an outcome-specific, dated
    Macro score is required in the regression base panel. Missing focal groups
    remain NaN so archived focal scores can be supplied in that panel.
    """
    model = _model_spec(config)
    raw = _read_csv(scores_path)
    provenance = {"impact", "strength", "model", "model_revision", "status", "prompt_hash",
                  "document_sha256", "request_hash", "strength_request_hash", "impact_explanation",
                  "strength_explanation", "renderer", "protocol_hash"}
    missing = provenance - set(raw.columns)
    if missing:
        raise ValueError(f"Missing score/provenance columns: {sorted(missing)}")
    frame = _validate_job_rows(raw, config)
    if not frame["status"].eq("completed").all():
        raise ValueError("Only completed score rows can be aggregated; dry-run plans are not scores")
    for col, expected in (("model", model["name"]), ("model_revision", model["revision"]),
                          ("renderer", RENDERER_VERSION), ("protocol_hash", _protocol_hash(model))):
        if not frame[col].eq(expected).all():
            raise ValueError(f"Mixed or mismatched {col}; keep one frozen scoring protocol per run")
    for col in ("prompt_hash", "document_sha256", "request_hash"):
        if not frame[col].str.fullmatch(r"[0-9a-f]{64}").all():
            raise ValueError(f"Invalid {col} provenance")
    if frame["impact_explanation"].str.strip().eq("").any():
        raise ValueError("Every score needs its original nonempty explanation")
    frame["impact"] = frame["impact"].map(lambda x: _csv_score(x, "impact"))
    eco = frame["scope"] == "ecosystem"
    if not frame.loc[eco, "strength_request_hash"].str.fullmatch(r"[0-9a-f]{64}").all():
        raise ValueError("Every ecosystem score needs its strength_request_hash")
    if frame.loc[eco, "strength_explanation"].str.strip().eq("").any():
        raise ValueError("Every ecosystem score needs its strength explanation")
    if frame.loc[~eco, "strength"].str.strip().ne("").any():
        raise ValueError("Focal scores must not carry relationship weights")
    frame.loc[eco, "strength"] = frame.loc[eco, "strength"].map(lambda x: _csv_score(x, "strength"))
    for doc_id, group in frame.groupby("doc_id", sort=False):
        if group["document_sha256"].nunique() != 1:
            raise ValueError(f"Conflicting document hashes for doc_id {doc_id!r}")
    for key, group in frame.loc[eco].groupby(
            ["firm_id", "source_id", "predictor_quarter", "role"], sort=False):
        if any(group[col].nunique() != 1 for col in ("strength", "strength_request_hash")):
            raise ValueError(f"A pair-quarter-role must have one frozen strength assessment: {key!r}")
    records = []
    for key, group in frame.groupby(["firm_id", "predictor_quarter", "outcome"], sort=True):
        focal = group[group["scope"] == "focal"]
        ecosystem = group[group["scope"] == "ecosystem"]
        focal_score = float(focal["impact"].mean()) if len(focal) else float("nan")
        if len(ecosystem):
            weights = ecosystem["strength"].astype(float)
            ecosystem_score = float((weights * ecosystem["impact"].astype(float)).sum() / weights.sum())
        else:
            ecosystem_score = float("nan")
        published = pd.to_datetime(group["published_at"], utc=True)
        available = list(published)
        if len(ecosystem):
            available.extend(pd.to_datetime(ecosystem["relationship_available_at"], utc=True))
        records.append({"firm_id": key[0], "predictor_quarter": key[1], "outcome": key[2],
                        "focal_score": focal_score, "ecosystem_score": ecosystem_score,
                        "signals_available_at": max(available).isoformat(),
                        "first_text_published_at": min(published).isoformat(),
                        "last_text_published_at": max(published).isoformat(),
                        "model_revision": model["revision"], "focal_assessments": len(focal),
                        "ecosystem_assessments": len(ecosystem),
                        "ecosystem_counterparties": ecosystem["source_id"].nunique()})
    return pd.DataFrame.from_records(records)
