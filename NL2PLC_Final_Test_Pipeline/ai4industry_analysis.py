"""Optional, non-invasive analysis of AI4INDUSTRY detailed inference outputs.

The validator's status and timestamps are taken from the generator outputs, not
reconstructed or estimated. Missing trace information is reported as unknown.

Supported JSONL contract (in each ST/Rust detailed row):
  analysis_trace: {
    "planner": {"attempts": [...]},  # ST row, optional
    "st":      {"attempts": [...]},  # ST row
    "rust":    {"attempts": [...]},  # Rust row
  }
Each attempt is a dict with:
  kind: "initial" | "repair"
  code: generated code string (or plan text for planner)
  generation_seconds: observed nonnegative number, optional
  validation_seconds: observed nonnegative number, optional
  valid: bool | None (None when validation not performed)
  errors: list[str | {category: str, message: str}], optional

The final predicted_st/rust_code and valid_generation are authoritative for
submission; attempt traces provide explanatory evidence and first-pass metrics.
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


def optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value in (0, 1) and type(value) in (int, float):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().casefold()
        if v in ("true", "1", "yes"):
            return True
        if v in ("false", "0", "no"):
            return False
    return None


def number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v < 0 or v != v or v == float("inf"):
        return None
    return v


def summation_known(values: Sequence[float | None]) -> float | None:
    return sum(v for v in values if v is not None) if any(v is not None for v in values) else None


def max_known(values: Sequence[float | None]) -> float | None:
    items = [v for v in values if v is not None]
    return round(max(items), 6) if items else None


def mean_known(values: Sequence[float | None]) -> float | None:
    items = [v for v in values if v is not None]
    return round(statistics.mean(items), 6) if items else None


def percentile_known(values: Sequence[float | None], fraction: float) -> float | None:
    items = sorted(v for v in values if v is not None)
    if not items:
        return None
    rank = (len(items) - 1) * fraction
    lo, hi = int(rank), min(int(rank) + 1, len(items) - 1)
    return round(items[lo] + (items[hi] - items[lo]) * (rank - lo), 6)


def norm_code(row: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def stage_attempts(row: Mapping[str, Any], stage: str) -> list[dict[str, Any]]:
    trace = row.get("analysis_trace")
    if not isinstance(trace, dict):
        return []
    stage_trace = trace.get(stage)
    if not isinstance(stage_trace, dict):
        return []
    attempts = stage_trace.get("attempts")
    if not isinstance(attempts, list):
        return []
    return [a for a in attempts if isinstance(a, dict)]


def classify_error(message: str, explicit_category: str | None) -> tuple[str, str]:
    if explicit_category and explicit_category.strip():
        return explicit_category.strip().lower().replace(" ", "_"), "explicit"
    text = message.lower()
    patterns = [
        ("address_contract", r"\baddress(?:es|ing)?\b|%[iq][wx]|\baddress mapping\b"),
        ("runtime_api", r"\b(?:runtime api|plc_io|plcio|read_input|write_output)\b"),
        ("compilation", r"\b(?:cargo|rustc|compile|compiler|unresolved import|cannot find crate)\b|error\[e\d{4}\]"),
        ("iec_structure", r"\b(?:end_program|end_function_block|var_input|var_output|function_block|iec structure)\b"),
        ("syntax", r"\b(?:syntax|parser?|unexpected token|missing semicolon|unclosed|unterminated)\b"),
        ("semantic_logic", r"\b(?:semantic|logic|behavior(?:al)?|functional|wrong output|incorrect transition)\b"),
    ]
    for name, pat in patterns:
        if re.search(pat, text):
            return name, "heuristic"
    return "other_or_unclassified", "heuristic"


def tokens_per_second(attempt: Mapping[str, Any]) -> float | None:
    count = number(attempt.get("generated_tokens"))
    seconds = number(attempt.get("generation_seconds"))
    return round(count / seconds, 4) if count is not None and seconds else None


def error_events(attempt: Mapping[str, Any]) -> list[Any]:
    errors = attempt.get("errors", [])
    if isinstance(errors, (str, dict)):
        errors = [errors]
    return errors if isinstance(errors, list) else []


def compare_lines(initial: str, final: str) -> dict[str, int]:
    before, after = initial.splitlines(), final.splitlines()
    added = removed = replaced_before = replaced_after = 0
    for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if tag == "insert":
            added += b1 - b0
        elif tag == "delete":
            removed += a1 - a0
        elif tag == "replace":
            replaced_before += a1 - a0
            replaced_after += b1 - b0
    return {
        "lines_added": added,
        "lines_removed": removed,
        "lines_replaced_old": replaced_before,
        "lines_replaced_new": replaced_after,
    }


def write_csv(path: Path, fieldnames: list[str], records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def dump_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


TASK_COLUMNS = [
    "id", "stage", "final_valid", "initial_valid", "attempts_logged", "repair_attempts_logged",
    "first_generation_seconds", "total_generation_seconds", "total_validation_seconds",
    "additional_repair_seconds", "tracked_attempt_seconds", "initial_code_available",
    "final_code_available", "code_changed", "lines_added", "lines_removed",
    "lines_replaced_old", "lines_replaced_new", "initial_error_count", "final_error_count",
    "trace_available", "trace_final_status_mismatch",
    "planner_initial_valid", "planner_final_valid", "planner_fallback_used",
    "planner_repair_attempts_used", "planner_generation_seconds", "planner_validation_seconds",
    "st_address_validation_seconds", "st_structure_validation_seconds",
    "rust_structure_validation_seconds", "rust_address_validation_seconds",
    "rust_io_contract_validation_seconds", "rust_cargo_validation_seconds",
    "rust_cargo_process_seconds", "rust_cargo_checks_invoked",
    "peak_cuda_allocated_mib", "peak_cuda_reserved_mib",
]
ATTEMPT_COLUMNS = [
    "id", "stage", "attempt_number", "kind", "valid", "generation_seconds",
    "validation_seconds", "error_count", "code_sha256", "code_length_chars",
    "input_tokens", "generated_tokens", "generated_tokens_per_second",
    "gpu_index", "gpu_device_name", "gpu_total_memory_mib",
    "cuda_baseline_allocated_mib", "cuda_baseline_reserved_mib",
    "cuda_peak_allocated_mib", "cuda_peak_reserved_mib",
    "cuda_peak_allocated_above_start_mib", "cuda_peak_reserved_above_start_mib",
    "rust_structure_validation_seconds", "rust_address_validation_seconds",
    "rust_io_contract_validation_seconds", "rust_cargo_validation_seconds",
    "rust_cargo_process_seconds", "rust_cargo_workspace_preparation_seconds",
    "rust_cargo_invoked",
]
ERROR_COLUMNS = ["id", "stage", "attempt_number", "kind", "category", "source", "message"]


def build_analysis_reports(
    records: list[dict[str, Any]],
    st_by_id: Mapping[str, Mapping[str, Any]],
    rust_by_id: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    run_timing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    task_rows: list[dict[str, Any]] = []
    attempt_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    mismatches: list[str] = []
    diffs_path = output_dir / "code_diffs"

    for rec in records:
        task_id = str(rec["id"])
        for stage, source, keys in (
            ("st", st_by_id.get(task_id, {}), ("predicted_st", "code")),
            ("rust", rust_by_id.get(task_id, {}), ("rust_code", "code")),
        ):
            final_code = norm_code(source, keys)
            final_valid = optional_bool(source.get("valid_generation"))
            attempts = stage_attempts(source, stage)
            initial_attempt = attempts[0] if attempts else {}
            first_code = initial_attempt.get("code") if isinstance(initial_attempt.get("code"), str) else ""
            initial_valid = optional_bool(initial_attempt.get("valid")) if attempts else None
            logged_repair_count = len(attempts) - 1 if attempts else None
            generation_seconds = [number(a.get("generation_seconds")) for a in attempts]
            validation_seconds = [number(a.get("validation_seconds")) for a in attempts]
            repair_seconds = (
                summation_known(generation_seconds[1:] + validation_seconds[1:]) if len(attempts) > 1
                else (0.0 if attempts else None)
            )
            diffs = compare_lines(first_code, final_code) if first_code and final_code else {}
            if first_code and final_code:
                snapshots.append({
                    "id": task_id, "stage": stage, "initial_code": first_code,
                    "final_code": final_code,
                    "initial_sha256": hashlib.sha256(first_code.encode()).hexdigest(),
                    "final_sha256": hashlib.sha256(final_code.encode()).hexdigest(),
                })
                diff = "".join(difflib.unified_diff(
                    first_code.splitlines(keepends=True), final_code.splitlines(keepends=True),
                    fromfile=f"{task_id}.{stage}.initial", tofile=f"{task_id}.{stage}.final",
                ))
                diffs_path.mkdir(exist_ok=True)
                (diffs_path / f"{task_id}_{stage}.diff").write_text(diff, encoding="utf-8")

            for index, a in enumerate(attempts):
                code = a.get("code", "")
                if not isinstance(code, str):
                    code = ""
                errors = a.get("errors", [])
                if isinstance(errors, (str, dict)):
                    errors = [errors]
                if not isinstance(errors, list):
                    errors = []
                attempt_rows.append({
                    "id": task_id, "stage": stage, "attempt_number": index,
                    "kind": str(a.get("kind", "initial" if index == 0 else "repair")),
                    "valid": optional_bool(a.get("valid")),
                    "generation_seconds": number(a.get("generation_seconds")),
                    "validation_seconds": number(a.get("validation_seconds")),
                    "error_count": len(errors),
                    "code_sha256": hashlib.sha256(code.encode()).hexdigest() if code else "",
                    "code_length_chars": len(code) if code else None,
                    "input_tokens": number(a.get("input_tokens")),
                    "generated_tokens": number(a.get("generated_tokens")),
                    "generated_tokens_per_second": tokens_per_second(a),
                    "gpu_index": a.get("gpu_index"),
                    "gpu_device_name": a.get("gpu_device_name"),
                    "gpu_total_memory_mib": number(a.get("gpu_total_memory_mib")),
                    "cuda_baseline_allocated_mib": number(a.get("cuda_baseline_allocated_mib")),
                    "cuda_baseline_reserved_mib": number(a.get("cuda_baseline_reserved_mib")),
                    "cuda_peak_allocated_mib": number(a.get("cuda_peak_allocated_mib")),
                    "cuda_peak_reserved_mib": number(a.get("cuda_peak_reserved_mib")),
                    "cuda_peak_allocated_above_start_mib": number(a.get("cuda_peak_allocated_above_start_mib")),
                    "cuda_peak_reserved_above_start_mib": number(a.get("cuda_peak_reserved_above_start_mib")),
                    "rust_structure_validation_seconds": number(a.get("structure_validation_seconds")) if stage == "rust" else None,
                    "rust_address_validation_seconds": number(a.get("address_validation_seconds")) if stage == "rust" else None,
                    "rust_io_contract_validation_seconds": number(a.get("io_contract_validation_seconds")) if stage == "rust" else None,
                    "rust_cargo_validation_seconds": number(a.get("cargo_validation_seconds")) if stage == "rust" else None,
                    "rust_cargo_process_seconds": number(a.get("cargo_process_seconds")) if stage == "rust" else None,
                    "rust_cargo_workspace_preparation_seconds": number(a.get("cargo_workspace_preparation_seconds")) if stage == "rust" else None,
                    "rust_cargo_invoked": optional_bool(a.get("cargo_invoked")) if stage == "rust" else None,
                })
                for err in errors:
                    msg = str(err.get("message", "")) if isinstance(err, dict) else str(err)
                    explicit = err.get("category") if isinstance(err, dict) else None
                    category, source_type = classify_error(msg, explicit)
                    error_rows.append({
                        "id": task_id, "stage": stage, "attempt_number": index,
                        "kind": "initial" if index == 0 else "repair",
                        "category": category, "source": source_type, "message": msg,
                    })

            if attempts and final_valid is not None and optional_bool(attempts[-1].get("valid")) is not None:
                if final_valid != optional_bool(attempts[-1].get("valid")):
                    mismatches.append(f"{task_id}:{stage}")

            def error_count(a: dict[str, Any]) -> int | None:
                if "errors" not in a:
                    return None
                errs = a["errors"]
                return len(errs) if isinstance(errs, list) else (1 if errs else 0)

            plan_source = st_by_id.get(task_id, {})
            plan_attempts = stage_attempts(plan_source, "planner")
            task_rows.append({
                "id": task_id,
                "stage": stage,
                "final_valid": final_valid,
                "initial_valid": initial_valid,
                "attempts_logged": len(attempts) if attempts else None,
                "repair_attempts_logged": logged_repair_count,
                "first_generation_seconds": generation_seconds[0] if attempts else None,
                "total_generation_seconds": summation_known(generation_seconds),
                "total_validation_seconds": summation_known(validation_seconds),
                "additional_repair_seconds": repair_seconds,
                "tracked_attempt_seconds": summation_known(generation_seconds + validation_seconds),
                "initial_code_available": bool(first_code),
                "final_code_available": bool(final_code),
                "code_changed": first_code != final_code if first_code and final_code else None,
                "lines_added": diffs.get("lines_added"),
                "lines_removed": diffs.get("lines_removed"),
                "lines_replaced_old": diffs.get("lines_replaced_old"),
                "lines_replaced_new": diffs.get("lines_replaced_new"),
                "initial_error_count": error_count(initial_attempt) if attempts else None,
                "final_error_count": error_count(attempts[-1]) if attempts else None,
                "trace_available": bool(attempts),
                "trace_final_status_mismatch": f"{task_id}:{stage}" in mismatches,
                "planner_initial_valid": optional_bool(plan_source.get("initial_plan_passed")) if stage == "st" else None,
                "planner_final_valid": (
                    optional_bool(plan_source.get("plan_check", {}).get("passed"))
                    if stage == "st" and isinstance(plan_source.get("plan_check"), dict) else None
                ),
                "planner_fallback_used": optional_bool(plan_source.get("plan_fallback_used")) if stage == "st" else None,
                "planner_repair_attempts_used": plan_source.get("plan_repair_attempts_used") if stage == "st" else None,
                "planner_generation_seconds": (
                    summation_known([number(x.get("generation_seconds")) for x in plan_attempts])
                    if stage == "st" else None
                ),
                "planner_validation_seconds": (
                    summation_known([number(x.get("validation_seconds")) for x in plan_attempts])
                    if stage == "st" else None
                ),
                "st_address_validation_seconds": (
                    summation_known([number(x.get("address_validation_seconds")) for x in attempts])
                    if stage == "st" else None
                ),
                "st_structure_validation_seconds": (
                    summation_known([number(x.get("structure_validation_seconds")) for x in attempts])
                    if stage == "st" else None
                ),
                "rust_structure_validation_seconds": (
                    summation_known([number(x.get("structure_validation_seconds")) for x in attempts])
                    if stage == "rust" else None
                ),
                "rust_address_validation_seconds": (
                    summation_known([number(x.get("address_validation_seconds")) for x in attempts])
                    if stage == "rust" else None
                ),
                "rust_io_contract_validation_seconds": (
                    summation_known([number(x.get("io_contract_validation_seconds")) for x in attempts])
                    if stage == "rust" else None
                ),
                "rust_cargo_validation_seconds": (
                    summation_known([number(x.get("cargo_validation_seconds")) for x in attempts])
                    if stage == "rust" else None
                ),
                "rust_cargo_process_seconds": (
                    summation_known([number(x.get("cargo_process_seconds")) for x in attempts])
                    if stage == "rust" else None
                ),
                "rust_cargo_checks_invoked": (
                    sum(x.get("cargo_invoked") is True for x in attempts)
                    if stage == "rust" and attempts else None
                ),
                "peak_cuda_allocated_mib": max_known([number(a.get("cuda_peak_allocated_mib")) for a in attempts]),
                "peak_cuda_reserved_mib": max_known([number(a.get("cuda_peak_reserved_mib")) for a in attempts]),
            })

    # Rust per-attempt validator component evidence, now measured internally
    # inside rust_common.validate_rust_candidate with perf_counter.
    rust_validation_columns = [
        "id", "attempt_number", "kind", "rust_valid", "rust_structure_passed",
        "address_passed", "runtime_io_passed", "static_passed", "cargo_available",
        "cargo_passed_when_available", "cargo_returncode", "cargo_invoked",
        "structure_validation_seconds", "address_validation_seconds",
        "io_contract_validation_seconds", "cargo_validation_seconds",
        "cargo_process_seconds", "cargo_workspace_preparation_seconds",
        "generation_seconds", "validation_seconds", "error_count", "compiler_diagnostics_excerpt",
    ]
    rust_validation_rows = []
    rust_comparison_columns = [
        "id", "skipped", "initial_valid", "final_valid", "repair_attempts",
        "initial_structure_passed", "final_structure_passed",
        "initial_address_passed", "final_address_passed",
        "initial_runtime_io_passed", "final_runtime_io_passed",
        "initial_cargo_available", "final_cargo_available",
        "initial_cargo_passed_when_available", "final_cargo_passed_when_available",
        "initial_error_count", "final_error_count", "code_changed",
        "lines_added", "lines_removed", "lines_replaced_old", "lines_replaced_new",
        "initial_generation_seconds", "repair_generation_and_validation_seconds",
        "total_validation_seconds", "total_structure_validation_seconds",
        "total_address_validation_seconds", "total_io_contract_validation_seconds",
        "total_cargo_validation_seconds", "total_cargo_process_seconds",
        "cargo_checks_invoked", "initial_cargo_phase_seconds", "final_cargo_phase_seconds",
    ]
    rust_comparison_rows = []
    for rec in records:
        task_id = str(rec["id"])
        source = rust_by_id.get(task_id, {})
        attempts = stage_attempts(source, "rust")
        histories = source.get("history", [])
        histories = histories if isinstance(histories, list) else []
        for i, a in enumerate(attempts):
            v = a.get("validator_components", {})
            v = v if isinstance(v, dict) else {}
            check = histories[i].get("validation", {}) if i < len(histories) and isinstance(histories[i], dict) else {}
            compiler = check.get("compiler_check", {}) if isinstance(check, dict) else {}
            compiler = compiler if isinstance(compiler, dict) else {}
            diagnostics = str(compiler.get("diagnostics") or "")
            rust_validation_rows.append({
                "id": task_id,
                "attempt_number": i,
                "kind": a.get("kind"),
                "rust_valid": optional_bool(a.get("valid")),
                "rust_structure_passed": optional_bool(v.get("structure_passed")),
                "address_passed": optional_bool(v.get("address_passed")),
                "runtime_io_passed": optional_bool(v.get("io_contract_passed")),
                "static_passed": optional_bool(v.get("static_passed")),
                "cargo_available": optional_bool(v.get("cargo_available")),
                "cargo_passed_when_available": optional_bool(v.get("cargo_passed_when_available")),
                "cargo_returncode": v.get("cargo_returncode"),
                "cargo_invoked": optional_bool(a.get("cargo_invoked")),
                "structure_validation_seconds": number(a.get("structure_validation_seconds")),
                "address_validation_seconds": number(a.get("address_validation_seconds")),
                "io_contract_validation_seconds": number(a.get("io_contract_validation_seconds")),
                "cargo_validation_seconds": number(a.get("cargo_validation_seconds")),
                "cargo_process_seconds": number(a.get("cargo_process_seconds")),
                "cargo_workspace_preparation_seconds": number(a.get("cargo_workspace_preparation_seconds")),
                "generation_seconds": number(a.get("generation_seconds")),
                "validation_seconds": number(a.get("validation_seconds")),
                "error_count": len(error_events(a)),
                "compiler_diagnostics_excerpt": diagnostics[:1000] if compiler.get("available") is True and compiler.get("passed") is False else "",
            })

        initial = attempts[0] if attempts else {}
        last = attempts[-1] if attempts else {}
        v0 = initial.get("validator_components", {}) if isinstance(initial.get("validator_components"), dict) else {}
        vf = last.get("validator_components", {}) if isinstance(last.get("validator_components"), dict) else {}
        code0 = initial.get("code") if isinstance(initial.get("code"), str) else ""
        code_final = norm_code(source, ("rust_code", "code"))
        change = compare_lines(code0, code_final) if code0 and code_final else {}
        repair_cost = summation_known([
            number(a.get(key)) for a in attempts[1:]
            for key in ("generation_seconds", "validation_seconds")
        ]) if len(attempts) > 1 else (0.0 if attempts else None)
        rust_comparison_rows.append({
            "id": task_id,
            "skipped": optional_bool(source.get("skipped")),
            "initial_valid": optional_bool(initial.get("valid")) if attempts else None,
            "final_valid": optional_bool(source.get("valid_generation")),
            "repair_attempts": len(attempts) - 1 if attempts else None,
            "initial_structure_passed": optional_bool(v0.get("structure_passed")),
            "final_structure_passed": optional_bool(vf.get("structure_passed")),
            "initial_address_passed": optional_bool(v0.get("address_passed")),
            "final_address_passed": optional_bool(vf.get("address_passed")),
            "initial_runtime_io_passed": optional_bool(v0.get("io_contract_passed")),
            "final_runtime_io_passed": optional_bool(vf.get("io_contract_passed")),
            "initial_cargo_available": optional_bool(v0.get("cargo_available")),
            "final_cargo_available": optional_bool(vf.get("cargo_available")),
            "initial_cargo_passed_when_available": optional_bool(v0.get("cargo_passed_when_available")),
            "final_cargo_passed_when_available": optional_bool(vf.get("cargo_passed_when_available")),
            "initial_error_count": len(error_events(initial)) if attempts else None,
            "final_error_count": len(error_events(last)) if attempts else None,
            "code_changed": code0 != code_final if code0 and code_final else None,
            **change,
            "initial_generation_seconds": number(initial.get("generation_seconds")),
            "repair_generation_and_validation_seconds": repair_cost,
            "total_validation_seconds": summation_known([
                number(a.get("validation_seconds")) for a in attempts
            ]),
            "total_structure_validation_seconds": summation_known([
                number(a.get("structure_validation_seconds")) for a in attempts
            ]),
            "total_address_validation_seconds": summation_known([
                number(a.get("address_validation_seconds")) for a in attempts
            ]),
            "total_io_contract_validation_seconds": summation_known([
                number(a.get("io_contract_validation_seconds")) for a in attempts
            ]),
            "total_cargo_validation_seconds": summation_known([
                number(a.get("cargo_validation_seconds")) for a in attempts
            ]),
            "total_cargo_process_seconds": summation_known([
                number(a.get("cargo_process_seconds")) for a in attempts
            ]),
            "cargo_checks_invoked": sum(a.get("cargo_invoked") is True for a in attempts) if attempts else None,
            "initial_cargo_phase_seconds": number(initial.get("cargo_validation_seconds")),
            "final_cargo_phase_seconds": number(last.get("cargo_validation_seconds")),
        })
    write_csv(output_dir / "analysis_rust_validator_attempts.csv", rust_validation_columns, rust_validation_rows)
    write_csv(output_dir / "analysis_rust_first_vs_final.csv", rust_comparison_columns, rust_comparison_rows)

    write_csv(output_dir / "analysis_per_task.csv", TASK_COLUMNS, task_rows)
    write_csv(output_dir / "analysis_attempts.csv", ATTEMPT_COLUMNS, attempt_rows)
    write_csv(output_dir / "analysis_errors.csv", ERROR_COLUMNS, error_rows)
    taxonomy = Counter((e["stage"], e["kind"], e["category"], e["source"]) for e in error_rows)
    write_csv(
        output_dir / "analysis_error_taxonomy.csv",
        ["stage", "attempt_kind", "category", "classification_source", "count"],
        [{"stage": k[0], "attempt_kind": k[1], "category": k[2], "classification_source": k[3], "count": v}
         for k, v in sorted(taxonomy.items())],
    )
    with (output_dir / "analysis_code_versions.jsonl").open("w", encoding="utf-8") as f:
        for row in snapshots:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stage_summaries: dict[str, Any] = {}
    for stage in ("st", "rust"):
        subset = [r for r in task_rows if r["stage"] == stage]
        first_known = [r for r in subset if r["initial_valid"] is not None]
        initially_invalid = [r for r in first_known if r["initial_valid"] is False]
        recovered = [r for r in initially_invalid if r["final_valid"] is True]
        initially_valid = [r for r in first_known if r["initial_valid"] is True]
        regression = [r for r in initially_valid if r["final_valid"] is False]
        stage_summaries[stage] = {
            "tasks": len(subset),
            "final_valid_count": sum(r["final_valid"] is True for r in subset),
            "final_invalid_or_unknown_count": sum(r["final_valid"] is not True for r in subset),
            "initial_status_known_count": len(first_known),
            "initial_valid_count": len(initially_valid),
            "initial_invalid_count": len(initially_invalid),
            "repair_success_count": len(recovered),
            "repair_success_rate_percent": round(100 * len(recovered) / len(initially_invalid), 4) if initially_invalid else None,
            "regressions_count": len(regression),
            "with_attempt_trace": sum(r["trace_available"] for r in subset),
            "with_initial_and_final_code": sum(r["initial_code_available"] and r["final_code_available"] for r in subset),
            "mean_logged_repair_attempts": mean_known([r["repair_attempts_logged"] for r in subset]),
            "mean_initial_generation_seconds": mean_known([r["first_generation_seconds"] for r in subset]),
            "mean_validation_seconds": mean_known([r["total_validation_seconds"] for r in subset]),
            "mean_additional_repair_seconds": mean_known([r["additional_repair_seconds"] for r in subset]),
            "p95_tracked_attempt_seconds": percentile_known([r["tracked_attempt_seconds"] for r in subset], 0.95),
            "peak_cuda_allocated_mib": max_known([r["peak_cuda_allocated_mib"] for r in subset]),
            "peak_cuda_reserved_mib": max_known([r["peak_cuda_reserved_mib"] for r in subset]),
        }

    # Rust sub-check means use executed attempts only. A Cargo check skipped
    # because of static errors or missing tooling is NOT counted as a zero.
    rust_traces = [
        attempt
        for rec in records
        for attempt in stage_attempts(rust_by_id.get(str(rec["id"]), {}), "rust")
    ]
    stage_summaries["rust"]["validator_component_mean_seconds_per_attempt"] = {
        component: mean_known([
            number(a.get(key)) for a in rust_traces
            if not invoked_only or a.get("cargo_invoked") is True
        ])
        for component, key, invoked_only in (
            ("structure", "structure_validation_seconds", False),
            ("address", "address_validation_seconds", False),
            ("io_contract", "io_contract_validation_seconds", False),
            ("cargo_phase_when_invoked", "cargo_validation_seconds", True),
            ("cargo_process_when_invoked", "cargo_process_seconds", True),
        )
    }
    stage_summaries["rust"]["cargo_checks_invoked_all_attempts"] = sum(
        a.get("cargo_invoked") is True for a in rust_traces
    )

    # Planner is in the ST detailed file; report only metrics observed in its own trace.
    plan_rows = []
    for rec in records:
        task_id = str(rec["id"])
        attempts = stage_attempts(st_by_id.get(task_id, {}), "planner")
        for i, a in enumerate(attempts):
            code = a.get("code", "")
            for err in error_events(a):
                msg = str(err.get("message", "")) if isinstance(err, dict) else str(err)
                explicit = err.get("category") if isinstance(err, dict) else None
                category, source_type = classify_error(msg, explicit)
                error_rows.append({
                    "id": task_id, "stage": "planner", "attempt_number": i,
                    "kind": str(a.get("kind", "initial" if i == 0 else "repair")),
                    "category": category, "source": source_type, "message": msg,
                })
            attempt_rows.append({
                "id": task_id, "stage": "planner", "attempt_number": i,
                "kind": str(a.get("kind", "initial" if i == 0 else "repair")),
                "valid": optional_bool(a.get("valid")),
                "generation_seconds": number(a.get("generation_seconds")),
                "validation_seconds": number(a.get("validation_seconds")),
                "error_count": len(error_events(a)),
                "code_sha256": hashlib.sha256(code.encode()).hexdigest() if isinstance(code, str) and code else "",
                "code_length_chars": len(code) if isinstance(code, str) else None,
                "input_tokens": number(a.get("input_tokens")),
                "generated_tokens": number(a.get("generated_tokens")),
                "generated_tokens_per_second": tokens_per_second(a),
                    "gpu_index": a.get("gpu_index"),
                    "gpu_device_name": a.get("gpu_device_name"),
                    "gpu_total_memory_mib": number(a.get("gpu_total_memory_mib")),
                    "cuda_baseline_allocated_mib": number(a.get("cuda_baseline_allocated_mib")),
                    "cuda_baseline_reserved_mib": number(a.get("cuda_baseline_reserved_mib")),
                    "cuda_peak_allocated_mib": number(a.get("cuda_peak_allocated_mib")),
                    "cuda_peak_reserved_mib": number(a.get("cuda_peak_reserved_mib")),
                    "cuda_peak_allocated_above_start_mib": number(a.get("cuda_peak_allocated_above_start_mib")),
                    "cuda_peak_reserved_above_start_mib": number(a.get("cuda_peak_reserved_above_start_mib")),
            })
        if attempts:
            plan_rows.append(attempts)
    write_csv(output_dir / "analysis_attempts.csv", ATTEMPT_COLUMNS, attempt_rows)
    stage_summaries["planner"] = {
        "tasks_with_attempt_trace": len(plan_rows),
        "initial_pass_count": sum(
            optional_bool(st_by_id.get(str(rec["id"]), {}).get("initial_plan_passed")) is True
            and bool(stage_attempts(st_by_id.get(str(rec["id"]), {}), "planner"))
            for rec in records
        ),
        "llm_repair_success_count": sum(
            optional_bool(st_by_id.get(str(rec["id"]), {}).get("initial_plan_passed")) is False
            and optional_bool(st_by_id.get(str(rec["id"]), {}).get("plan_check", {}).get("passed")) is True
            and optional_bool(st_by_id.get(str(rec["id"]), {}).get("plan_fallback_used")) is not True
            and bool(stage_attempts(st_by_id.get(str(rec["id"]), {}), "planner"))
            for rec in records
        ),
        "deterministic_fallback_count": sum(
            optional_bool(st_by_id.get(str(rec["id"]), {}).get("plan_fallback_used")) is True
            for rec in records
        ),
        "mean_logged_repair_attempts": mean_known([len(a) - 1 for a in plan_rows]),
        "mean_total_generation_seconds": mean_known([
            summation_known([number(x.get("generation_seconds")) for x in a]) for a in plan_rows
        ]),
    }

    # Rewrite error outputs after including planner diagnostics (if observed).
    write_csv(output_dir / "analysis_errors.csv", ERROR_COLUMNS, error_rows)
    taxonomy = Counter((e["stage"], e["kind"], e["category"], e["source"]) for e in error_rows)
    write_csv(
        output_dir / "analysis_error_taxonomy.csv",
        ["stage", "attempt_kind", "category", "classification_source", "count"],
        [{"stage": k[0], "attempt_kind": k[1], "category": k[2],
          "classification_source": k[3], "count": v} for k, v in sorted(taxonomy.items())],
    )

    # Cross-stage outcomes reveal pipeline consistency, not causal error attribution.
    joint = Counter()
    for rec in records:
        task_id = str(rec["id"])
        st_status = optional_bool(st_by_id.get(task_id, {}).get("valid_generation"))
        rust_status = optional_bool(rust_by_id.get(task_id, {}).get("valid_generation"))
        st_label = "unknown" if st_status is None else ("pass" if st_status else "fail")
        rust_label = "unknown" if rust_status is None else ("pass" if rust_status else "fail")
        joint[f"st_{st_label}__rust_{rust_label}"] += 1

    # Task throughput is a run-level wall-clock metric, not model tokens/second.
    # Do not claim a benchmark from assemble-only or resumed/incomplete runs.
    runner_mode = run_timing.get("mode") if isinstance(run_timing, Mapping) else None
    stage_metrics = (run_timing.get("stage_runs_this_invocation", [])
                     if isinstance(run_timing, Mapping) else [])
    stage_events = {row.get("stage"): row for row in stage_metrics if isinstance(row, dict)}
    throughput = {"end_to_end_tasks_per_second": None,
                  "planner_st_tasks_per_second": None,
                  "rust_tasks_per_second": None,
                  "throughput_definition": "Distinct released test tasks divided by observed wall seconds; includes generation, repair, validation, load, and I/O."}
    if runner_mode == "inference-or-resume":
        for stage_name, key in (("planner_st", "planner_st_tasks_per_second"),
                                ("rust", "rust_tasks_per_second")):
            event = stage_events.get(stage_name)
            duration = number(event.get("wall_seconds")) if isinstance(event, dict) else None
            if duration and event.get("exit_code") == 0:
                throughput[key] = round(len(records) / duration, 6)
        if len(stage_events) == 2 and all(stage_events[k].get("exit_code") == 0 for k in ("planner_st", "rust")):
            duration = number(run_timing.get("runner_wall_seconds"))
            if duration:
                throughput["end_to_end_tasks_per_second"] = round(len(records) / duration, 6)

    summary = {
        "throughput": throughput,
        "note": "All absent measurements are null/unknown, never estimated. Final valid_generation is a validator status, not semantic correctness.",
        "task_count": len(records),
        "joint_final_validation_outcomes": dict(sorted(joint.items())),
        "rust_skipped_count": sum(
            optional_bool(rust_by_id.get(str(rec["id"]), {}).get("skipped")) is True
            for rec in records
        ),
        "stages": stage_summaries,
        "errors_logged": len(error_rows),
        "trace_final_status_mismatches": mismatches,
        "runner_wall_clock": dict(run_timing) if run_timing else None,
    }
    dump_json(output_dir / "analysis_summary.json", summary)
    return summary
