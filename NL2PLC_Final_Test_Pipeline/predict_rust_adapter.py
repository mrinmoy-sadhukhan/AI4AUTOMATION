#!/usr/bin/env python3
"""Generate Rust from repaired PLAN + ST, then validate and repair."""

from __future__ import annotations

import argparse
import json
from time import perf_counter
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from analysis_trace_helpers import (
    AttemptTrace, Stopwatch, cuda_memory_snapshot,
    start_cuda_memory_probe, finish_cuda_memory_probe,
)

from rust_common import (
    extract_instruction,
    extract_plan,
    extract_plc_addresses,
    extract_st,
    normalized,
    read_jsonl,
    sequence_similarity,
    strip_outer_markdown_fence,
    validate_rust_candidate,
    write_jsonl,
)
from rust_prompts import make_repair_rust_messages, make_rust_code_messages


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust-adapter", required=True)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--submission-output", type=Path, default=None)
    parser.add_argument("--reference-jsonl", type=Path, default=None)
    parser.add_argument("--runtime-root", type=Path, default=None)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=3500)
    parser.add_argument(
        "--repair-attempts", type=int, default=2, choices=(0, 1, 2, 3, 4)
    )
    parser.add_argument(
        "--repair-temperature",
        type=float,
        default=0.20,
        help="Sampling temperature for repair calls only; initial generation is deterministic.",
    )
    parser.add_argument("--repair-top-p", type=float, default=0.90)
    parser.add_argument("--cargo-timeout", type=int, default=120)
    parser.add_argument("--allow-missing-cargo", action="store_true")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.is_file():
        raise FileNotFoundError(args.input_jsonl)
    if args.reference_jsonl is not None and not args.reference_jsonl.is_file():
        raise FileNotFoundError(args.reference_jsonl)
    if args.runtime_root is None:
        args.runtime_root = Path(__file__).resolve().parent / "rust_runtime"
    if not args.runtime_root.is_dir():
        raise FileNotFoundError(args.runtime_root)
    if args.max_seq_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("sequence length and output budget must be positive")
    if args.max_new_tokens >= args.max_seq_length:
        raise ValueError("--max-new-tokens must be less than --max-seq-length")
    if args.repair_temperature < 0:
        raise ValueError("--repair-temperature cannot be negative")
    if not 0 < args.repair_top_p <= 1:
        raise ValueError("--repair-top-p must be in (0, 1]")


def load_generator(
    model_path: str,
    max_seq_length: int,
    seed: int,
) -> tuple[Any, Any, Callable[..., str]]:
    import torch
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(seed)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def generate(
        messages: list[dict[str, str]],
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_p: float = 0.90,
    ) -> str:
        generation_gpu_probe = start_cuda_memory_probe()
        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda")
        if input_ids.shape[-1] + max_new_tokens > max_seq_length:
            raise ValueError(
                f"prompt ({input_ids.shape[-1]}) + output budget "
                f"({max_new_tokens}) exceeds max sequence length "
                f"({max_seq_length})"
            )
        attention_mask = torch.ones_like(input_ids)
        generation_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "use_cache": True,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature > 0:
            generation_kwargs.update(temperature=temperature, top_p=top_p)
        with torch.inference_mode():
            output = model.generate(**generation_kwargs)
        generated_ids = output[0, input_ids.shape[-1] :]
        generate.last_token_counts = {
            "input_tokens": int(input_ids.shape[-1]),
            "generated_tokens": int(generated_ids.shape[-1]),
        }
        generated_text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()
        generate.last_gpu_memory = finish_cuda_memory_probe(generation_gpu_probe)
        return generated_text

    return model, tokenizer, generate


def compact_plan_steps(plan: dict[str, Any] | None) -> list[str]:
    if not isinstance(plan, dict):
        return []
    steps = plan.get("ordered_logic", [])
    if not isinstance(steps, list):
        return []
    output: list[str] = []
    for item in steps:
        if isinstance(item, dict) and str(item.get("behavior", "")).strip():
            output.append(str(item["behavior"]).strip())
        elif str(item).strip():
            output.append(str(item).strip())
    return output


def reference_rust_by_id(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    output: dict[str, str] = {}
    for index, row in enumerate(read_jsonl(path), start=1):
        source_id = str(row.get("id", f"row_{index:04d}"))
        for key in ("final_rust", "reference_rust", "rust_code"):
            value = str(row.get(key, "")).strip()
            if value:
                output[source_id] = value
                break
    return output


def upstream_status(record: dict[str, Any]) -> dict[str, Any]:
    plan_check = record.get("plan_check")
    address_check = record.get("address_check")
    structure_check = record.get("structure_check")
    return {
        "plan_passed": plan_check.get("passed")
        if isinstance(plan_check, dict)
        else None,
        "st_address_passed": address_check.get("passed")
        if isinstance(address_check, dict)
        else None,
        "st_structure_passed": structure_check.get("passed")
        if isinstance(structure_check, dict)
        else None,
        "st_valid_generation": record.get("valid_generation"),
    }


def bounded_errors(check: dict[str, Any], max_chars: int = 8000) -> list[str]:
    output: list[str] = []
    used = 0
    for item in check.get("issues", []) or []:
        text = " ".join(str(item).split())
        remaining = max_chars - used
        if remaining <= 0:
            break
        text = text[:remaining]
        if text:
            output.append(text)
            used += len(text)
    return output or ["candidate failed Rust validation"]


def skipped_rust_check(reason: str) -> dict[str, Any]:
    return {
        "passed": False,
        "static_passed": False,
        "structure_check": {"passed": False, "issues": [reason]},
        "address_check": {"passed": False, "issues": [reason]},
        "io_contract_check": {"passed": False, "issues": [reason]},
        "compiler_check": {
            "available": False,
            "passed": False,
            "returncode": None,
            "diagnostics": "cargo check skipped because upstream ST is unavailable",
        },
        "issues": [reason],
    }


def _issue_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()] if str(value).strip() else []


def rust_error_events(check: dict[str, Any]) -> list[dict[str, str]]:
    """Use actual validator component diagnostics; do not infer code correctness."""
    categories = {
        "structure_check": "rust_structure",
        "address_check": "address_contract",
        "io_contract_check": "runtime_api",
    }
    result: list[dict[str, str]] = []
    for key, category in categories.items():
        component = check.get(key)
        if not isinstance(component, dict) or component.get("passed") is not False:
            continue
        for msg in _issue_list(component.get("issues")):
            result.append({"category": category, "message": msg})

    compiler = check.get("compiler_check")
    if isinstance(compiler, dict) and compiler.get("available") is True and compiler.get("passed") is False:
        diagnostics = str(compiler.get("diagnostics") or "").strip()
        if diagnostics:
            # Preserve complete compiler output in the original 'history' check;
            # bound analysis fields so one compiler failure does not dominate CSVs.
            result.append({"category": "compilation", "message": diagnostics[:3000]})
        else:
            result.append({"category": "compilation", "message": "cargo check failed without diagnostics"})

    # Keep the parent-level issues only when sub-check diagnostics were absent;
    # otherwise most validators repeat each component issue at the parent level.
    if not result:
        for msg in _issue_list(check.get("issues")):
            result.append({"category": "rust_validation", "message": msg})
    return result


def validation_components(check: dict[str, Any]) -> dict[str, Any]:
    """Record observed sub-check outcomes, not fabricated sub-check runtimes."""
    compiler = check.get("compiler_check")
    compiler = compiler if isinstance(compiler, dict) else {}
    result: dict[str, Any] = {}
    for key in ("structure_check", "address_check", "io_contract_check"):
        item = check.get(key)
        result[key.replace("_check", "_passed")] = item.get("passed") if isinstance(item, dict) else None
    timing = check.get("validation_timing_seconds")
    timing = timing if isinstance(timing, dict) else {}
    result.update({
        "static_passed": check.get("static_passed"),
        "cargo_invoked": compiler.get("cargo_invoked"),
        "structure_validation_seconds": timing.get("structure"),
        "address_validation_seconds": timing.get("address"),
        "io_contract_validation_seconds": timing.get("io_contract"),
        "cargo_validation_seconds": timing.get("cargo"),
        "cargo_process_seconds": compiler.get("cargo_process_seconds"),
        "cargo_workspace_preparation_seconds": compiler.get("workspace_preparation_seconds"),
        "cargo_available": compiler.get("available"),
        "cargo_passed_when_available": (
            compiler.get("passed") if compiler.get("available") is True else None
        ),
        "cargo_returncode": compiler.get("returncode"),
    })
    return result


def add_rust_trace(
    trace: AttemptTrace,
    kind: str,
    code: str,
    check: dict[str, Any],
    generation: Callable[..., str],
    generation_seconds: float | None,
    validation_seconds: float | None,
) -> None:
    trace.add(
        kind,
        code,
        bool(check.get("passed")),
        rust_error_events(check),
        generation_seconds,
        validation_seconds,
    )
    components = validation_components(check)
    trace.attempts[-1]["validator_components"] = components
    # Flatten observed component runtimes into the analysis trace. All missing
    # values (e.g. Cargo skipped after static failure) stay None.
    for key in (
        "cargo_invoked", "structure_validation_seconds", "address_validation_seconds",
        "io_contract_validation_seconds", "cargo_validation_seconds",
        "cargo_process_seconds", "cargo_workspace_preparation_seconds",
    ):
        trace.attempts[-1][key] = components.get(key)
    tokens = getattr(generation, "last_token_counts", None)
    if isinstance(tokens, dict):
        trace.attempts[-1].update(tokens)
    memory = getattr(generation, "last_gpu_memory", None)
    if isinstance(memory, dict):
        trace.attempts[-1].update(memory)


def total_stage_seconds(attempts: list[dict[str, Any]], key: str) -> float | None:
    values = [a.get(key) for a in attempts]
    known = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(sum(known), 6) if known else None


def main() -> None:
    run_started = perf_counter()
    args = parse_args()
    validate_args(args)
    records = read_jsonl(args.input_jsonl)
    if args.max_examples is not None:
        records = records[: args.max_examples]
    references = reference_rust_by_id(args.reference_jsonl)
    with Stopwatch() as rust_load_watch:
        model, tokenizer, generate = load_generator(
            args.rust_adapter,
            args.max_seq_length,
            args.seed,
        )

    gpu_memory_after_model_load = cuda_memory_snapshot()
    results: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        source_id = str(record.get("id", f"row_{index:04d}"))
        instruction = extract_instruction(record)
        addresses = extract_plc_addresses(instruction)
        try:
            plan = extract_plan(record)
            st_code = extract_st(record)
        except ValueError as exc:
            reason = f"upstream record skipped: {exc}"
            check = skipped_rust_check(reason)
            result = {
                "id": source_id,
                "source_row": record.get("source_row"),
                "mode": "rust_adapter",
                "instruction": instruction,
                "addresses": addresses,
                "generated_plan": record.get("generated_plan"),
                "source_st": "",
                "upstream_status": upstream_status(record),
                "rust_code": "",
                "code": "",
                "rust_check": check,
                "initial_rust_passed": False,
                "rust_repair_attempts_used": 0,
                "rust_repaired_successfully": False,
                "valid_generation": False,
                "skipped": True,
                "skip_reason": reason,
                "history": [],
                "analysis_trace": {"rust": AttemptTrace().to_dict()},
                "initial_rust": None,
                "initial_rust_valid": None,
                "rust_code_changed_after_repair": None,
                "phase_timing_seconds": {
                    "rust_generation": None,
                    "rust_validation": None,
                },
            }
            results.append(result)
            write_jsonl(args.output_jsonl, results)
            print(f"[RUST {index}/{len(records)}] {source_id} skipped: {reason}")
            continue
        messages = make_rust_code_messages(instruction, addresses, plan, st_code)
        history: list[dict[str, Any]] = []
        rust_trace = AttemptTrace()
        with Stopwatch() as initial_generation_watch:
            raw = generate(messages, args.max_new_tokens)
        code = strip_outer_markdown_fence(raw)
        with Stopwatch() as initial_validation_watch:
            check = validate_rust_candidate(
                instruction,
                code,
                args.runtime_root,
                cargo_timeout=args.cargo_timeout,
                allow_missing_cargo=args.allow_missing_cargo,
            )
        add_rust_trace(
            rust_trace, "initial", code, check, generate,
            initial_generation_watch.seconds, initial_validation_watch.seconds,
        )
        history.append(
            {
                "attempt": 0,
                "task_type": "RUST_CODE",
                "raw_output": raw,
                "rust_code": code,
                "validation": check,
                "generation_seconds": initial_generation_watch.seconds,
                "validation_seconds": initial_validation_watch.seconds,
            }
        )

        initial_passed = bool(check["passed"])
        for repair_index in range(1, args.repair_attempts + 1):
            if check["passed"]:
                break
            errors = bounded_errors(check)
            messages = make_repair_rust_messages(
                instruction,
                addresses,
                plan,
                st_code,
                code,
                errors,
            )
            with Stopwatch() as repair_generation_watch:
                raw = generate(
                    messages,
                    args.max_new_tokens,
                    temperature=args.repair_temperature,
                    top_p=args.repair_top_p,
                )
            code = strip_outer_markdown_fence(raw)
            with Stopwatch() as repair_validation_watch:
                check = validate_rust_candidate(
                    instruction,
                    code,
                    args.runtime_root,
                    cargo_timeout=args.cargo_timeout,
                    allow_missing_cargo=args.allow_missing_cargo,
                )
            add_rust_trace(
                rust_trace, "repair", code, check, generate,
                repair_generation_watch.seconds, repair_validation_watch.seconds,
            )
            history.append(
                {
                    "attempt": repair_index,
                    "task_type": "REPAIR_RUST",
                    "validator_errors_given": errors,
                    "raw_output": raw,
                    "rust_code": code,
                    "validation": check,
                    "generation_seconds": repair_generation_watch.seconds,
                    "validation_seconds": repair_validation_watch.seconds,
                }
            )

        result: dict[str, Any] = {
            "id": source_id,
            "source_row": record.get("source_row"),
            "mode": "rust_adapter",
            "instruction": instruction,
            "addresses": addresses,
            "generated_plan": plan,
            "source_st": st_code,
            "upstream_status": upstream_status(record),
            "rust_code": code,
            "code": code,
            "rust_check": check,
            "initial_rust_passed": initial_passed,
            "rust_repair_attempts_used": len(history) - 1,
            "rust_repaired_successfully": not initial_passed and bool(check["passed"]),
            "valid_generation": bool(check["passed"]),
            "skipped": False,
            "history": history,
            "analysis_trace": {"rust": rust_trace.to_dict()},
            "initial_rust": history[0]["rust_code"],
            "initial_rust_valid": initial_passed,
            "rust_code_changed_after_repair": history[0]["rust_code"] != code,
            "phase_timing_seconds": {
                "rust_generation": total_stage_seconds(rust_trace.attempts, "generation_seconds"),
                "rust_validation": total_stage_seconds(rust_trace.attempts, "validation_seconds"),
            },
        }
        reference = references.get(source_id)
        if reference is not None:
            result["reference_rust"] = reference
            result["exact_match"] = normalized(code) == normalized(reference)
            result["sequence_similarity"] = sequence_similarity(code, reference)
        results.append(result)
        write_jsonl(args.output_jsonl, results)
        print(
            f"[RUST {index}/{len(records)}] {source_id} "
            f"initial={initial_passed} final={check['passed']} "
            f"repairs={len(history) - 1}"
        )

    with Stopwatch() as rust_unload_watch:
        del model
        del tokenizer
    write_jsonl(args.output_jsonl, results)
    if args.submission_output is not None:
        write_jsonl(
            args.submission_output,
            [
                {
                    "id": row["id"],
                    "language": "Rust",
                    "solution_plan": compact_plan_steps(row["generated_plan"]),
                    "code": row["rust_code"],
                }
                for row in results
            ],
        )

    attempted = [row for row in results if row["rust_repair_attempts_used"] > 0]
    comparable = [row for row in results if "reference_rust" in row]
    metrics = {
        "mode": "rust_adapter",
        "examples": len(results),
        "skipped_upstream_count": sum(bool(row.get("skipped")) for row in results),
        "initial_rust_pass_rate": mean(
            bool(row["initial_rust_passed"]) for row in results
        )
        if results
        else None,
        "final_rust_pass_rate": mean(
            bool(row["valid_generation"]) for row in results
        )
        if results
        else None,
        "repair_attempted_count": len(attempted),
        "repair_success_count": sum(
            bool(row["rust_repaired_successfully"]) for row in results
        ),
        "repair_success_rate_when_attempted": mean(
            bool(row["rust_repaired_successfully"]) for row in attempted
        )
        if attempted
        else None,
        "address_contract_pass_rate": mean(
            bool(row["rust_check"]["address_check"]["passed"]) for row in results
        )
        if results
        else None,
        "io_api_contract_pass_rate": mean(
            bool(row["rust_check"]["io_contract_check"]["passed"])
            for row in results
        )
        if results
        else None,
        "static_structure_pass_rate": mean(
            bool(row["rust_check"]["structure_check"]["passed"])
            for row in results
        )
        if results
        else None,
        "generated_rust_count": sum(not bool(row.get("skipped")) for row in results),
        "first_pass_rust_valid_count": sum(
            row.get("initial_rust_valid") is True for row in results
        ),
        "mean_initial_rust_generation_seconds": mean([
            row["analysis_trace"]["rust"]["attempts"][0]["generation_seconds"]
            for row in results if row["analysis_trace"]["rust"]["attempts"]
        ]) if any(row["analysis_trace"]["rust"]["attempts"] for row in results) else None,
        "mean_total_rust_validation_seconds": mean([
            row["phase_timing_seconds"]["rust_validation"]
            for row in results if row["phase_timing_seconds"]["rust_validation"] is not None
        ]) if any(row["phase_timing_seconds"]["rust_validation"] is not None for row in results) else None,
        "mean_rust_structure_validator_seconds_per_attempt": mean([
            a["structure_validation_seconds"]
            for row in results for a in row["analysis_trace"]["rust"]["attempts"]
            if a.get("structure_validation_seconds") is not None
        ]) if any(a.get("structure_validation_seconds") is not None
                 for row in results for a in row["analysis_trace"]["rust"]["attempts"]) else None,
        "mean_rust_address_validator_seconds_per_attempt": mean([
            a["address_validation_seconds"]
            for row in results for a in row["analysis_trace"]["rust"]["attempts"]
            if a.get("address_validation_seconds") is not None
        ]) if any(a.get("address_validation_seconds") is not None
                 for row in results for a in row["analysis_trace"]["rust"]["attempts"]) else None,
        "mean_rust_io_api_validator_seconds_per_attempt": mean([
            a["io_contract_validation_seconds"]
            for row in results for a in row["analysis_trace"]["rust"]["attempts"]
            if a.get("io_contract_validation_seconds") is not None
        ]) if any(a.get("io_contract_validation_seconds") is not None
                 for row in results for a in row["analysis_trace"]["rust"]["attempts"]) else None,
        "mean_rust_cargo_phase_seconds_when_checked": mean([
            a["cargo_validation_seconds"]
            for row in results for a in row["analysis_trace"]["rust"]["attempts"]
            if a.get("cargo_invoked") is True and a.get("cargo_validation_seconds") is not None
        ]) if any(a.get("cargo_invoked") is True and a.get("cargo_validation_seconds") is not None
                 for row in results for a in row["analysis_trace"]["rust"]["attempts"]) else None,
        "mean_rust_cargo_process_seconds_when_invoked": mean([
            a["cargo_process_seconds"]
            for row in results for a in row["analysis_trace"]["rust"]["attempts"]
            if a.get("cargo_invoked") is True and a.get("cargo_process_seconds") is not None
        ]) if any(a.get("cargo_invoked") is True and a.get("cargo_process_seconds") is not None
                 for row in results for a in row["analysis_trace"]["rust"]["attempts"]) else None,
        "cargo_checks_invoked_all_attempts": sum(
            a.get("cargo_invoked") is True
            for row in results for a in row["analysis_trace"]["rust"]["attempts"]
        ),
        "cargo_pass_rate_when_invoked_all_attempts": mean([
            a.get("validator_components", {}).get("cargo_passed_when_available") is True
            for row in results for a in row["analysis_trace"]["rust"]["attempts"]
            if a.get("cargo_invoked") is True
        ]) if any(a.get("cargo_invoked") is True
                 for row in results for a in row["analysis_trace"]["rust"]["attempts"]) else None,
        "mean_additional_repair_seconds": mean([
            sum(float(a["generation_seconds"] or 0.0) + float(a["validation_seconds"] or 0.0)
                for a in row["analysis_trace"]["rust"]["attempts"][1:])
            for row in results if row["analysis_trace"]["rust"]["attempts"]
        ]) if any(row["analysis_trace"]["rust"]["attempts"] for row in results) else None,
        "rust_model_load_seconds": rust_load_watch.seconds,
        "gpu_memory_after_model_load": gpu_memory_after_model_load,
        "rust_model_unload_seconds": rust_unload_watch.seconds,
        "rust_full_script_wall_seconds": round(perf_counter() - run_started, 6),
        "cargo_available_count": sum(
            bool(row["rust_check"]["compiler_check"]["available"])
            for row in results
        ),
        "cargo_pass_rate": mean(
            row["rust_check"]["compiler_check"]["passed"] is True
            for row in results
        )
        if results
        else None,
        "cargo_pass_rate_when_available": mean([
            bool(row["rust_check"]["compiler_check"]["passed"])
            for row in results if bool(row["rust_check"]["compiler_check"].get("available"))
        ]) if any(bool(row["rust_check"]["compiler_check"].get("available")) for row in results) else None,
        "cargo_passed_verified_count": sum(
            row["rust_check"]["compiler_check"].get("available") is True
            and row["rust_check"]["compiler_check"].get("passed") is True
            for row in results
        ),
        "cargo_not_available_count": sum(
            row["rust_check"]["compiler_check"].get("available") is not True
            for row in results if not bool(row.get("skipped"))
        ),
        "note": (
            "For verified compilation, use cargo_pass_rate_when_invoked_all_attempts; "
            "cargo_pass_rate_when_available is a legacy binary-availability metric "
            "and can include static-invalid (compiler-skipped) rows. "
            "valid_generation is validator acceptance, not execution correctness."
        ),
        "exact_match_rate": mean(bool(row["exact_match"]) for row in comparable)
        if comparable
        else None,
        "mean_sequence_similarity": mean(
            float(row["sequence_similarity"]) for row in comparable
        )
        if comparable
        else None,
    }
    metrics_path = args.output_jsonl.with_suffix(".metrics.json")
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()