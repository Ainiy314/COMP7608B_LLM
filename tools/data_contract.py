"""Offline, non-mutating evidence checks; never authorize deletion or answer selection."""
from __future__ import annotations

import math
import numbers
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def validate_contract(frame: pd.DataFrame, contract: dict | None, *, data_sha256: str) -> dict:
    """Check caller-verified metadata against an identified source frame.

    Source positions refer to this frame, so callers must supply the original
    source frame and its actual file digest. Verification is a caller assertion,
    not inferred from the presence of a citation.
    """
    if contract is None:
        return {"status": "no_contract", "rules": [], "deletion_authorized": False}
    try:
        _validate_schema(frame, contract, data_sha256)
    except (ValueError, TypeError, KeyError) as exc:
        return {"status": "invalid_contract", "error": str(exc), "rules": [], "deletion_authorized": False}
    reports = []
    for rule in contract["rules"]:
        rows = []
        for position in range(len(frame)):
            value = frame[rule["column"]].iloc[position]
            other = frame[rule["other_column"]].iloc[position] if rule["kind"] == "compare" else None
            outcome = _check(value, other, rule)
            rows.append({"source_position": position, "data_sha256": data_sha256,
                         "value": value, "other_value": other, "outcome": outcome,
                         "rule_id": rule["rule_id"]})
        counts = {key: sum(row["outcome"] == key for row in rows) for key in ("pass", "violation", "unknown")}
        reports.append({"rule_id": rule["rule_id"], "source": rule["source"],
                        "status": "violation" if counts["violation"] else "unknown" if counts["unknown"] else "pass",
                        "counts": counts, "rows": rows})
    return {"status": "checked", "rules": reports, "deletion_authorized": False,
            "answer_correctness": "not_assessed"}


def _validate_schema(frame, contract, digest):
    if not isinstance(contract, dict) or contract.get("schema_version") != 1:
        raise ValueError("unsupported contract schema")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("expected lowercase SHA256")
    if contract.get("data_sha256") != digest:
        raise ValueError("data digest mismatch")
    rules = contract.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError("nonempty rules required")
    seen = set()
    if not frame.columns.is_unique:
        raise ValueError("duplicate column names")
    for r in rules:
        if not isinstance(r, dict):
            raise ValueError("rule must be an object")
        identity = r.get("rule_id")
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("unique rule_id required")
        seen.add(identity)
        source = r.get("source")
        if not isinstance(source, dict) or source.get("verified") is not True or any(
            not isinstance(source.get(k), str) or not source[k].strip() for k in ("path", "location", "excerpt")
        ):
            raise ValueError("verified source with path, location and excerpt required")
        if r.get("column") not in frame.columns:
            raise ValueError("unknown column")
        kind = r.get("kind")
        if kind not in ("range", "type", "nullable", "compare"):
            raise ValueError("unknown rule kind")
        if kind == "range":
            lo, hi = r.get("low"), r.get("high")
            if not all(_numeric(v) for v in (lo, hi)) or lo > hi:
                raise ValueError("invalid finite bounds")
            if any(type(r.get(k, True)) is not bool for k in ("include_low", "include_high")):
                raise ValueError("bounds inclusivity must be boolean")
        if kind == "type" and r.get("type") not in ("number", "integer", "string", "boolean"):
            raise ValueError("unsupported type")
        if kind == "nullable" and type(r.get("allowed")) is not bool:
            raise ValueError("nullable allowed must be boolean")
        if kind == "compare":
            if r.get("other_column") not in frame.columns or r.get("operator") not in ("le", "lt", "eq"):
                raise ValueError("invalid comparison")
            if not isinstance(r.get("unit"), str) or not r["unit"].strip():
                raise ValueError("explicit shared unit required")
    # Reject incompatible declarations before examining observed values.
    for column in frame.columns:
        column_rules = [r for r in rules if r["column"] == column]
        types = {r["type"] for r in column_rules if r["kind"] == "type"}
        if len(types) > 1 and types != {"number", "integer"}:
            raise ValueError("conflicting type rules")
        ranges = [r for r in column_rules if r["kind"] == "range"]
        if ranges:
            if types and not types <= {"number", "integer"}:
                raise ValueError("range requires numeric type")
            low = max(r["low"] for r in ranges)
            high = min(r["high"] for r in ranges)
            low_closed = all(r.get("include_low", True) for r in ranges if r["low"] == low)
            high_closed = all(r.get("include_high", True) for r in ranges if r["high"] == high)
            if low > high or low == high and not (low_closed and high_closed):
                raise ValueError("conflicting range rules")
            if "integer" in types:
                first = math.ceil(low) if low_closed else math.floor(low) + 1
                last = math.floor(high) if high_closed else math.ceil(high) - 1
                if first > last:
                    raise ValueError("range admits no integer")


def _numeric(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def _check(value: Any, other: Any, rule: dict) -> str:
    missing = pd.isna(value) or isinstance(value, str) and not value.strip()
    if rule["kind"] == "nullable":
        valid = not missing or rule["allowed"]
    elif missing:
        return "unknown"
    elif rule["kind"] == "type":
        valid = {"number": _numeric(value), "integer": _numeric(value) and float(value).is_integer(),
                 "string": isinstance(value, str), "boolean": isinstance(value, (bool,))}[rule["type"]]
    elif rule["kind"] == "range":
        if not _numeric(value):
            return "unknown"
        valid = (value >= rule["low"] if rule.get("include_low", True) else value > rule["low"]) and (
            value <= rule["high"] if rule.get("include_high", True) else value < rule["high"])
    else:
        if not _numeric(value) or not _numeric(other):
            return "unknown"
        valid = {"le": value <= other, "lt": value < other, "eq": value == other}[rule["operator"]]
    return "pass" if valid else "violation"


def load_contract_data(data_path, contract_path, *, source_root):
    """Host-only CSV loader binding frame, file digest and cited source excerpts."""
    raw = Path(data_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    root = Path(source_root).resolve()
    for rule in contract.get("rules", []):
        source = rule.get("source", {})
        path = (root / source.get("path", "")).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("source must be a file within source_root")
        excerpt = source.get("excerpt")
        if not isinstance(excerpt, str) or not excerpt.strip() or excerpt not in path.read_text(encoding="utf-8"):
            raise ValueError("source excerpt not found")
    import io
    frame = pd.read_csv(io.BytesIO(raw))
    report = validate_contract(frame, contract, data_sha256=digest)
    if report["status"] != "checked":
        raise ValueError(report.get("error", "invalid contract"))
    return frame, contract, digest


def write_audit(report, directory):
    """Content-addressed complete audit, with a bounded model-facing summary."""
    def scalar(value):
        if hasattr(value, "item"):
            return value.item()
        return str(value)
    payload = json.dumps(report, ensure_ascii=False, default=scalar, sort_keys=True, indent=2)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"contract-{digest}.json"
    path.write_bytes(payload.encode("utf-8"))
    return {"audit_path": str(path.resolve()), "audit_sha256": digest,
            "status": report["status"], "rule_count": len(report.get("rules", [])),
            "rows_displayed": 0, "full_evidence_in_artifact": True,
            "deletion_authorized": False}


def assess_removals(report, contract, removed_positions):
    """Conservative eligibility evidence, never selects a candidate answer.

    Only explicit host policy on a violated rule supports removal. All remaining
    violations and unknowns block forwarding a preference to the analyst.
    """
    removed = list(removed_positions)
    if report.get("status") != "checked":
        return {"status": "inconclusive", "reason": "no valid contract evidence", "actions": []}
    rules = {r["rule_id"]: r for r in contract["rules"]}
    by_position = {}
    for result in report["rules"]:
        for row in result["rows"]:
            by_position.setdefault(row["source_position"], []).append(row)
    if len(set(removed)) != len(removed) or any(type(p) is not int or p not in by_position for p in removed):
        return {"status": "inconclusive", "reason": "invalid source positions", "actions": []}
    actions = []
    for position in removed:
        basis = [r["rule_id"] for r in by_position[position]
                 if r["outcome"] == "violation" and rules[r["rule_id"]].get("on_violation") == "drop_row"]
        actions.append({"source_position": position, "action": "proposed_drop", "rule_ids": basis,
                        "supported": bool(basis)})
    unresolved = any(r["outcome"] != "pass" for p, rows in by_position.items() if p not in removed for r in rows)
    eligible = all(a["supported"] for a in actions) and not unresolved
    return {"status": "eligible" if eligible else "inconclusive", "actions": actions,
            "unresolved_retained_rows": unresolved, "answer_correctness": "not_assessed"}
