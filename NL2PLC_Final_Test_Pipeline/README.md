# AI4INDUSTRY inference diagnostics (Planner/ST/Rust instrumented)

This package extends the Excel-workbook runner without altering model prompts,
adapters, generation parameters, validator rules, or repair budgets. The provided
`predict_two_adapter.py` now writes **observed task-level Planner/ST generation
and validation times**, including every actual LLM repair attempt, plus the
initial and final ST code. The Rust generator is now also instrumented, with observed timing for each
initial/repair LLM invocation and every Rust validation sub-check,
including the separately timed Cargo subprocess where it executes.

## Files

- `predict_two_adapter.py`: instrumented version of the uploaded Planner/ST
  generator; same modes, CLI arguments, and existing output fields, with extra
  `analysis_trace`, candidate code, per-attempt timings, and model-load timings.
- `predict_rust_adapter.py`: instrumented version of the supplied Rust
  generator. Its original validation and repair behavior is preserved, and the
  detailed output records initial/final Rust, token counts, compiler outcome,
  per-attempt errors, and timing.
- `rust_common.py`: supplied Rust contract and Cargo validation functions,
  extended with structure, address, runtime I/O, and Cargo timing while retaining
  the existing pass/fail decisions and validator result keys.
- `run_final_test_instrumented.py`: adapted top-level runner; still invokes
  `predict_two_adapter.py` then `predict_rust_adapter.py`, and creates the same
  submission workbook/report files as the original.
- `ai4industry_analysis.py`: reports, validator-error taxonomy, code diffs,
  repair-rate computations.
- `analysis_trace_helpers.py`: lightweight stopwatch/attempt-trace helpers,
  now directly imported by both generator scripts.

Copy the six `.py` files into the directory containing `nl2plc_common.py`,
`two_adapter_prompts.py`, `rust_prompts.py`,
`rust_runtime/`, and `data/`.
**Back up the existing `predict_two_adapter.py`, `predict_rust_adapter.py`,
and `rust_common.py` before replacing them.** The
unchanged project dependencies are still needed, including Unsloth/PyTorch for
actual inference and `openpyxl` for the workbook runner.

### Analyze already generated outputs (no GPU/model needed)

```bash
python run_final_test_instrumented.py \
  --assemble-only \
  --test-xlsx data/Test-Dataset-AI4Industrial-Automation.xlsx \
  --output-dir runs/final_test \
  --expected-results 30
```

This requires `runs/final_test/st_detailed.jsonl` and
`runs/final_test/rust_detailed.jsonl`. Without attempt traces, the final status
and code are reported but the initially generated code, repair success rate,
per-task time, and error taxonomy are **unknown** (never fabricated).

### Run the inference plus measurement

```bash
python run_final_test_instrumented.py \
  --planner-adapter PATH_TO_PLANNER_FINAL_ADAPTER \
  --coder-adapter PATH_TO_ST_FINAL_ADAPTER \
  --rust-adapter PATH_TO_RUST_FINAL_ADAPTER \
  --output-dir runs/experiment_diagnostics \
  --monitor-gpu
```

Use `--monitor-gpu` only where `nvidia-smi` is present. GPU statistics are
**device-wide** and therefore may include other processes; they are not a
reliable per-process or peak allocation measurement. GPU polling is optional.

### GPU memory, GPU capacity, and tasks per second

Run a **fresh, non-resumed** inference with `--monitor-gpu` to collect all measurements.
The new `analysis_summary.json` has `throughput.end_to_end_tasks_per_second`,
`throughput.planner_st_tasks_per_second`, and `throughput.rust_tasks_per_second`.
These are **completed test tasks per wall second**, not generated tokens per
second; the denominator includes model loading, validation, repair, and I/O.
The end-to-end rate is intentionally `null` for assemble-only/resumed or
incomplete runs.

`analysis_attempts.csv` now includes these per-model-generation fields:

- `gpu_total_memory_mib` and `gpu_device_name`: PyTorch's device-capacity and
  model's selected device (for example, installed GPU memory capacity).
- `cuda_baseline_allocated_mib`, `cuda_baseline_reserved_mib`: PyTorch allocator
  state immediately before a generation attempt, **including loaded weights**.
- `cuda_peak_allocated_mib` and `cuda_peak_reserved_mib`: CUDA allocator peak
  within that generation attempt, **including persistent loaded weights**.
- `cuda_peak_allocated_above_start_mib` and
  `cuda_peak_reserved_above_start_mib`: observed peaks above the baseline.
  These numbers are *not* a measurement of the model weights' checkpoint size.

`analysis_per_task.csv` contains per-ST-task and per-Rust-task observed
`peak_cuda_allocated_mib`/`peak_cuda_reserved_mib`; `analysis_summary.json`
also reports each stage's observed maximum. `st_detailed.metrics.json` and
`rust_detailed.metrics.json` include GPU allocator memory after each model load
(`gpu_memory_after_model_load`), allowing planner/ST/Rust comparison.

When `--monitor-gpu` is enabled, `runner_stage_events.jsonl` logs the
**device-wide** observed peak VRAM usage and physical capacity for each GPU
as `gpu_peak_memory_used_mib_by_index` and
`gpu_device_capacity_mib_by_index`, plus `gpu_mean_utilization_percent`
and `gpu_peak_utilization_percent`. These device-wide values can include other
processes. GPU polling can miss brief spikes; the PyTorch memory numbers
cover only its allocator, not CUDA context and external allocations. Do not
confuse either with disk model size. Measurements are only populated by
running the instrumented scripts with CUDA; older traces cannot recover them.

The logged `planner_st` subprocess time **includes both planning and ST**, as
well as model loads and validation. `rust` time likewise includes startup,
model loading, validation and repair. Do not label them pure model generation
times. For Planner/ST/Rust, per-task and per-attempt timing is available via
the `analysis_trace` fields in their respective detailed JSONL outputs **when
those files were produced by the instrumented generators**.

**To collect new traces, run a fresh inference** (for example, a new output
directory without `--resume`). Reassembling or resuming old detailed JSONL
files cannot reconstruct the timestamps or code history of earlier runs.

### Per-task trace contract

The provided Planner/ST generator **already records** each attempt using the
contract below; you do not need to edit its loops again. Planner `fallback`
is stored separately from `attempts` to avoid counting deterministic fallback
as a successful LLM repair. In `oracle_plan` mode, oracle validation is stored
under `planner.oracle_plan`, not as a model-generated first pass.

The supplied Rust generator now implements this `analysis_trace.rust`
contract directly:

```python
rust_trace = AttemptTrace()
# Record the true initial candidate, each executed validator call, and each
# actual repair attempt, using the same Stopwatch/trace.add pattern.
detailed_row["analysis_trace"] = {"rust": rust_trace.to_dict()}
```

Example output row fragment (all times are examples, **not measured results**):

```json
{
  "id": "test_0001",
  "predicted_st": "FINAL ST CODE",
  "valid_generation": true,
  "analysis_trace": {
    "st": {
      "attempts": [
        {"kind":"initial","code":"INITIAL ST CODE", "valid":false,
         "generation_seconds":1.2,"validation_seconds":0.01,
         "errors":[{"category":"address_contract","message":"invalid I/O address"}]},
        {"kind":"repair","code":"FINAL ST CODE", "valid":true,
         "generation_seconds":0.7,"validation_seconds":0.01,"errors":[]}
      ]
    }
  }
}
```

Avoid recording synthetic/inferred timestamps. Preserve validation diagnostics
as returned, and distinguish a skipped validation (`valid: null`) from a failed
validation (`valid: false`). Capture initial candidates **before** they are
replaced in memory. For performance comparisons use the same test rows and
configuration; logging itself adds some overhead.

## Analysis outputs

| File | Meaning |
|---|---|
| `runner_timing.json` | Wall-clock duration of this runner invocation and executed subprocesses |
| `runner_stage_events.jsonl` | Persistent timing events (also includes incomplete/failed stage launches) |
| `analysis_summary.json` | Aggregate ST/Rust first-pass, repair, errors and timing, when observable |
| `analysis_per_task.csv` | Task-stage status, observed phase times, repair count and changed-line counts |
| `analysis_attempts.csv` | Each initial/repair attempt, model token throughput, PyTorch GPU allocation peaks and GPU capacity |
| `analysis_errors.csv` | Individual validator diagnostics with category/source |
| `analysis_error_taxonomy.csv` | Counts by Planner/ST/Rust, initial/repair, category |
| `analysis_rust_validator_attempts.csv` | Per Rust attempt: structure, address, I/O, Cargo-phase and Cargo-subprocess timing, whether Cargo actually ran, statuses and diagnostic excerpt |
| `analysis_rust_first_vs_final.csv` | Per task: before/after Rust validator outcomes, repair cost, summed sub-check timings, Cargo invocations and changed-line counts |
| `analysis_code_versions.jsonl` | Initial and final candidate strings, where available |
| `code_diffs/test_XXXX_st.diff` | Unified code changes (only when both versions exist) |

Heuristic error categories are **text pattern matches**, not ground truth.
Prefer explicit categories returned by validators. First-pass statistics are
computed only for records that contain the first attempt's validation status.

## Limitations and reviewer-valid evidence

- `valid_generation` indicates the implemented validator accepted the output,
  **not** independently measured semantic or physical PLC correctness.
- Repair success rate uses initially invalid, **observed** tasks as denominator.
- Both uploaded inference generators and the supplied `rust_common.py` are
  integrated and syntax-checked. Synthetic tests verify static-validation
  failures, a passing mocked Cargo check, Cargo missing, timeout, and missing
  runtime files. Actual GPU inference and actual Cargo compilation were **not**
  benchmarked in this environment.
- `rust_common.py` adds `validation_timing_seconds` to each Rust validator
  response, containing `structure`, `address`, `io_contract`, `cargo`, and
  `total` (wall seconds). `cargo` includes the Cargo check function and temporary
  runtime preparation when static validation passes. It is `null` if static
  validation fails. `compiler_check.cargo_process_seconds` measures the
  compiler subprocess **only when invoked**; otherwise it is `null`. The
  compiler also records `cargo_invoked` and workspace preparation time.
- Cargo `available=False` does **not** count as verified compilation success.
  The existing `cargo_pass_rate_when_available` can include static-invalid
  tasks when Cargo exists but is skipped, so the new
  `cargo_pass_rate_when_invoked_all_attempts` is preferable for actual checked
  candidates. The legacy `cargo_pass_rate` remains unchanged for compatibility.
- `--allow-missing-cargo` still follows the original project's acceptance rule:
  a static-valid output can count as `valid_generation=True` without Cargo.
  Such outputs must **not** be reported as compiler-verified.
- No ST/Rust model, checkpoint, dataset or local GPU was provided, so inference
  performance cannot be measured in this sandbox. Synthetic unit tests validate
  report logic, not research performance.
- Use `--resume` with caution: like the original, it only reuses stage results
  when every item has an accepted final generation. Otherwise it regenerates.

## Tested

The runner, Planner/ST generator, and Rust generator were tested using mocked
models/validators and synthetic data. Rust tests exercised failed-to-valid
repair, first-pass success, upstream skip, compilation diagnostics, report
creation, and code differences. Existing Planner/ST mock tests also passed.
These checks verify file creation, code diffing, summary computations, and
subprocess wall timing, **not actual model inference performance**.

The summary also records joint final ST/Rust pass/fail counts and the number of
Rust rows explicitly marked as skipped. Correlation does not establish why a
Rust generation failed; model/validator traces and controlled ablations are
needed for causal claims.

## Additional Planner/ST output fields

Each record in `st_detailed.jsonl` now retains the original outputs and adds:

- `analysis_trace.planner.attempts` and `analysis_trace.st.attempts`, including
  the initial candidate and each actual LLM repair, with generation and
  validation durations in seconds.
- `analysis_trace.planner.fallback`, only when deterministic plan fallback runs,
  with **separate** measured build/validation durations.
- `analysis_trace.st.attempts[].address_validation_seconds` and
  `.structure_validation_seconds` for the two actual ST validators.
- `initial_st`, `initial_st_valid`, `st_repair_attempts_used`,
  `st_repaired_successfully`, `st_code_changed_after_repair`, and
  `phase_timing_seconds` for direct per-task interpretation.
- `input_tokens` and `generated_tokens` for each real model invocation.
  These counts include the tokenizer-defined tokens and are not identical to
  word counts. Timing includes prompt formatting/tokenization and decoding,
  not just GPU kernel execution.

The generated `.metrics.json` also adds model load/unload durations, ST
first-pass and repaired-success counts, and full Planner/ST wall duration.
All times are **observed only when run**; we did not infer benchmark values.

### Important reviewer distinction

A structural or address-contract validator pass does not establish PLC runtime
semantics, safety, or successful compilation. Separate execution/test evidence
would be needed for those claims. Error categories identify the validator family
that raised the issue, not a verified cause of the failure.

## Additional Rust output fields

Each generated task in `rust_detailed.jsonl` now includes:

- `analysis_trace.rust.attempts`: initial and every executed repair, original
  candidate code, generation/validation seconds, validator error categories,
  generated tokens, and sub-check statuses.
- `initial_rust`, `initial_rust_valid`, and
  `rust_code_changed_after_repair`.
- `phase_timing_seconds.rust_generation` and `.rust_validation` (sum of
  observed attempt durations; excludes model load, file I/O, and prompts
  assembled outside the timed generator call).
- All existing `history` and `rust_check` fields, unchanged, plus per-attempt
  generation and validation timings in `history`.

The Rust `.metrics.json` includes mean initial generation, validation, and
additional repair seconds; script/model-load wall timing; final Cargo results
**only when Cargo is available**; separately measured sub-check means,
actual Cargo invocation counts and skipped-upstream counts.

### Missing data and measurement scope

No actual GPU inference was run in this sandbox, so all task-level duration
values must be collected on the user's machine. Historical JSONL files do
not contain retrospectively measurable durations. The `rust_runtime` directory and the other original project modules must
be present for real execution. Validator
acceptance does not prove functional equivalence, execution safety, or
physical PLC behavior.

## Rust validator timing: example fields (schema only)

Inside each Rust candidate's `history[i].validation` and the final
`rust_check`:

```json
{
  "validation_timing_seconds": {
    "structure": null,
    "address": null,
    "io_contract": null,
    "cargo": null,
    "total": null
  },
  "compiler_check": {
    "cargo_invoked": false,
    "cargo_process_seconds": null,
    "workspace_preparation_seconds": null
  }
}
```

These `null` values **illustrate the field names only**: actual static-check
times are measured during each validation call. Cargo-phase time remains null
when static validation fails. Cargo subprocess time remains null when Cargo was
not launched. The `analysis_rust_validator_attempts.csv`,
`analysis_rust_first_vs_final.csv`, and `analysis_summary.json` export these
values for reviewer-oriented ablations.

### Instrumentation verification

The supplied `rust_common.py` was tested with a static-validation failure,
missing Cargo with the original allow-missing setting, successful mocked Cargo
compilation, Cargo timeout, and an incomplete runtime. The modified
`predict_rust_adapter.py` was also run through a synthetic failed-then-repaired
case with mocked model and compiler calls. The analysis CSV and JSON reporting
was checked for each validator component's timing and compiler-invoked flag.
This does not establish actual generation speed, GPU memory consumption, or
compiler success on your local installation.
