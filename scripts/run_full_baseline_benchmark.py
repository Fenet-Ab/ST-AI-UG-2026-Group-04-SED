"""Resumable symbolic regression benchmark with persistent workers and incremental I/O.

Key operational properties:
- Appends result rows directly to baseline_results.csv (O(1) RAM, O(N) disk writes).
- Appends generation rows directly to generation_metrics.csv, deduplicated per run key.
- Keeps baseline_results.json as a lightweight checkpoint and running summary only.
- Reuses persistent spawned workers (separate phase for PySR/Julia) with periodic
  restarts so Julia boots once per worker lifetime instead of once per run.
- Polls active workers via connection.wait(timeout=0.05) instead of sleep(0.2).
- Retains failed and timed-out rows in CSV and retries them automatically on resume.
- Preserves all scientific settings: 112 equations, 5 methods, seeds 0-29,
  sigmas {0, 0.01, 0.05}, full training split (--subset-size 1000000), budget 1000.
"""

import argparse
import csv
import datetime as dt
import gc
import io
import json
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vrc_gp.baselines import (
    StandardGPBaseline,
    ParsimonyPressureGPBaseline,
    FullVRCGPBaseline,
    GPLearnBaseline,
    PySRBaseline,
    RESULT_FIELDS,
    evaluate_baseline,
)
from src.vrc_gp.data_loader import load_problem


DIMENSIONS_DIR = PROJECT_ROOT / "data" / "evaluation"

METHOD_NAMES = [
    "Standard GP",
    "Parsimony Pressure GP",
    "Full VRC-GP",
    "gplearn",
    "PySR",
]

IDENTITY_FIELDS = [
    "benchmark",
    "equation",
    "noise_sigma",
    "noise_std",
    "seed",
    "training_samples",
]

MAIN_FIELDS = RESULT_FIELDS + IDENTITY_FIELDS
assert len(MAIN_FIELDS) == len(set(MAIN_FIELDS)), "Duplicate column in MAIN_FIELDS"

GENERATION_FIELDS = IDENTITY_FIELDS + [
    "method",
    "generation",
    "best_fitness",
    "best_rmse",
    "best_size",
    "best_depth",
    "time_seconds",
    "memory_current_mb",
    "memory_peak_mb",
    "total_evaluations",
]
assert len(GENERATION_FIELDS) == len(set(GENERATION_FIELDS)), (
    "Duplicate column in GENERATION_FIELDS"
)


# ---------------------------------------------------------------------
# Dataset and baseline helpers
# ---------------------------------------------------------------------

def load_dimensions(benchmark):
    path = DIMENSIONS_DIR / benchmark / "variable_dimensions_preview.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def discover_equations(benchmark):
    path = DIMENSIONS_DIR / benchmark / "ground_truth.json"
    with path.open(encoding="utf-8") as f:
        metadata = json.load(f)
    return sorted(metadata.keys())


def get_variable_dimensions(dimensions, equation):
    entry = dimensions[equation]
    variable_names = entry["input_variables"]
    dimension_map = entry["input_dimensions"]
    return [
        tuple(float(value) for value in dimension_map[name])
        for name in variable_names
    ]


def create_methods(seed, variable_dimensions, budget):
    """Create fresh baseline instances for one experiment."""
    common = {
        "population_size": 30,
        "generations": 50,
        "max_depth": 5,
        "random_seed": seed,
        "max_evaluations": budget,
    }

    return {
        "Standard GP": StandardGPBaseline(
            **common,
            variable_dimensions=variable_dimensions,
        ),
        "Parsimony Pressure GP": ParsimonyPressureGPBaseline(
            **common,
            variable_dimensions=variable_dimensions,
        ),
        "Full VRC-GP": FullVRCGPBaseline(
            **common,
            variable_dimensions=variable_dimensions,
            constant_optimization_rate=0.05,
            constant_optimization_iterations=5,
        ),
        "gplearn": GPLearnBaseline(
            population_size=40,
            generations=25,
            random_seed=seed,
            max_evaluations=budget,
        ),
        "PySR": PySRBaseline(
            random_seed=seed,
            max_evaluations=budget,
        ),
    }


# ---------------------------------------------------------------------
# Identity and incremental persistence helpers
# ---------------------------------------------------------------------

def make_run_key(row):
    """Unique identity for one (benchmark, equation, sigma, seed, method) run."""
    return (
        row["benchmark"],
        row["equation"],
        round(float(row["noise_sigma"]), 12),
        int(row["seed"]),
        row["method"],
    )


def _format_csv_line(row, fieldnames):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writerow(row)
    return buf.getvalue()


def _format_csv_lines(rows, fieldnames):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writerows(rows)
    return buf.getvalue()


def ensure_csv_header(path, fieldnames):
    """Create CSV with header if missing/empty; verify header matches otherwise."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            f.flush()
        return

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)

    if header != fieldnames:
        raise ValueError(
            f"Existing CSV header mismatch in {path}.\n"
            f"Expected: {fieldnames}\n"
            f"Found:    {header}\n"
            "Use a new output directory or --no-resume."
        )


def _safe_float(value):
    if value is None or value == "":
        return None
    try:
        out = float(value)
        return out if np.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _safe_int(value):
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _safe_bool(value):
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return None
    s = str(value).strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return None


def _extract_compact_summary(row, budget):
    status = row.get("status")
    evals = _safe_int(row.get("total_evaluations"))
    within = _safe_bool(row.get("within_budget"))
    near = (
        evals is not None
        and budget > 0
        and abs(evals - budget) / budget <= 0.05
    )
    return (
        status,
        within,
        near,
        _safe_float(row.get("test_nrmse")),
        evals,
        _safe_float(row.get("runtime_seconds")),
        _safe_float(row.get("peak_rss_memory_mb")),
        row.get("method"),
    )


def scan_existing_results(csv_path, generation_csv_path, budget):
    """Stream existing CSVs to recover completed keys and compact summary state."""
    completed = set()
    latest_by_key = {}
    logged_gen_runs = set()
    total_csv_rows = 0
    total_gen_rows = 0
    skipped_malformed = 0

    if csv_path.exists() and csv_path.stat().st_size > 0:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    key = make_run_key(row)
                except (KeyError, TypeError, ValueError):
                    skipped_malformed += 1
                    continue
                total_csv_rows += 1
                latest_by_key[key] = _extract_compact_summary(row, budget)
                if row.get("status") in ("success", "unavailable"):
                    completed.add(key)

    if generation_csv_path.exists() and generation_csv_path.stat().st_size > 0:
        with generation_csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    key = make_run_key(row)
                except (KeyError, TypeError, ValueError):
                    skipped_malformed += 1
                    continue
                total_gen_rows += 1
                logged_gen_runs.add(key)

    return (
        completed,
        latest_by_key,
        logged_gen_runs,
        total_csv_rows,
        total_gen_rows,
        skipped_malformed,
    )


def build_checkpoint_summary(
    config,
    expected_total,
    completed,
    latest_by_key,
    total_csv_rows,
    total_gen_rows,
    csv_path,
    generation_csv_path,
    budget,
):
    """Build a small constant-size JSON checkpoint and summary."""
    status_counts = {
        "success": 0,
        "failed": 0,
        "timeout": 0,
        "unavailable": 0,
    }
    within_budget_count = 0
    near_budget_count = 0
    per_method = {
        m: {
            "runs": 0,
            "success": 0,
            "failed": 0,
            "timeout": 0,
            "unavailable": 0,
            "within_budget": 0,
            "within_5pct_budget": 0,
            "nrmse_sum": 0.0,
            "nrmse_count": 0,
            "evals_sum": 0,
            "evals_count": 0,
            "runtime_sum": 0.0,
            "runtime_count": 0,
            "max_rss_mb": 0.0,
        }
        for m in METHOD_NAMES
    }

    for entry in latest_by_key.values():
        status, within, near, nrmse, evals, rt, rss, method = entry
        if status in status_counts:
            status_counts[status] += 1
        ms = per_method.setdefault(
            method,
            {
                "runs": 0,
                "success": 0,
                "failed": 0,
                "timeout": 0,
                "unavailable": 0,
                "within_budget": 0,
                "within_5pct_budget": 0,
                "nrmse_sum": 0.0,
                "nrmse_count": 0,
                "evals_sum": 0,
                "evals_count": 0,
                "runtime_sum": 0.0,
                "runtime_count": 0,
                "max_rss_mb": 0.0,
            },
        )
        ms["runs"] += 1
        if status in ms:
            ms[status] += 1
        if status == "success":
            if within is True:
                within_budget_count += 1
                ms["within_budget"] += 1
            if near:
                near_budget_count += 1
                ms["within_5pct_budget"] += 1
            if nrmse is not None:
                ms["nrmse_sum"] += nrmse
                ms["nrmse_count"] += 1
            if evals is not None:
                ms["evals_sum"] += evals
                ms["evals_count"] += 1
            if rt is not None:
                ms["runtime_sum"] += rt
                ms["runtime_count"] += 1
            if rss is not None and rss > ms["max_rss_mb"]:
                ms["max_rss_mb"] = rss

    per_method_summary = {}
    for method, ms in per_method.items():
        per_method_summary[method] = {
            "runs": ms["runs"],
            "success": ms["success"],
            "failed": ms["failed"],
            "timeout": ms["timeout"],
            "unavailable": ms["unavailable"],
            "within_budget": ms["within_budget"],
            "within_5pct_budget": ms["within_5pct_budget"],
            "mean_test_nrmse": (
                round(ms["nrmse_sum"] / ms["nrmse_count"], 6)
                if ms["nrmse_count"] > 0
                else None
            ),
            "mean_total_evaluations": (
                round(ms["evals_sum"] / ms["evals_count"], 2)
                if ms["evals_count"] > 0
                else None
            ),
            "mean_runtime_seconds": (
                round(ms["runtime_sum"] / ms["runtime_count"], 4)
                if ms["runtime_count"] > 0
                else None
            ),
            "max_rss_mb": round(ms["max_rss_mb"], 2),
        }

    return {
        "schema_version": "2.0-incremental",
        "configuration": config,
        "last_updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "expected_total_runs": expected_total,
        "completed_runs": len(completed),
        "remaining_runs": max(0, expected_total - len(completed)),
        "unique_recorded_runs": len(latest_by_key),
        "total_csv_rows": total_csv_rows,
        "generation_records_written": total_gen_rows,
        "successful_runs": status_counts["success"],
        "within_budget_runs": within_budget_count,
        "within_5pct_budget_runs": near_budget_count,
        "failed_runs": status_counts["failed"],
        "timed_out_runs": status_counts["timeout"],
        "unavailable_runs": status_counts["unavailable"],
        "evaluation_budget": budget,
        "per_method_summary": per_method_summary,
        "files": {
            "baseline_results_csv": str(csv_path),
            "generation_metrics_csv": str(generation_csv_path),
        },
    }


def save_checkpoint_json(json_path, summary):
    """Atomically write the lightweight checkpoint JSON."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = json_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=True)
    tmp.replace(json_path)


def make_failed_row(
    method_name,
    error,
    benchmark,
    equation,
    sigma,
    noise_std,
    seed,
    training_samples,
    status="failed",
):
    """Create a complete schema-compatible failure or timeout row."""
    row = {field: None for field in MAIN_FIELDS}
    row.update({
        "method": method_name,
        "status": status,
        "error": str(error),
        "benchmark": benchmark,
        "equation": equation,
        "noise_sigma": float(sigma),
        "noise_std": noise_std,
        "seed": int(seed),
        "training_samples": training_samples,
    })
    return row


def get_generation_records(model, identity, method_name):
    """Extract real generation logs without fabricating metrics."""
    logs = getattr(model, "generation_log", None)
    if logs is None and hasattr(model, "get_generation_log"):
        logs = model.get_generation_log()
    if not logs:
        return []

    records = []
    for entry in logs:
        record = dict(identity)
        record["method"] = method_name
        for field in GENERATION_FIELDS:
            if field in entry:
                record[field] = entry[field]
        records.append(record)
    return records


def print_summary(summary):
    print("\n" + "=" * 105)
    print("BASELINE BENCHMARK SUMMARY")
    print("=" * 105)
    print(
        f"{'Method':24s} | {'Runs':>5s} | {'OK':>5s} | {'Fail':>4s} | {'TO':>3s} | "
        f"{'InB':>5s} | {'MeanNRMSE':>9s} | {'MeanEvals':>9s} | {'MeanT(s)':>8s} | {'MaxRSS(MB)':>10s}"
    )
    print("-" * 105)
    for method, ms in summary["per_method_summary"].items():
        nrmse = f"{ms['mean_test_nrmse']:.5f}" if ms["mean_test_nrmse"] is not None else "-"
        evals = f"{ms['mean_total_evaluations']:.1f}" if ms["mean_total_evaluations"] is not None else "-"
        rt = f"{ms['mean_runtime_seconds']:.3f}" if ms["mean_runtime_seconds"] is not None else "-"
        print(
            f"{method:24s} | {ms['runs']:5d} | {ms['success']:5d} | {ms['failed']:4d} | "
            f"{ms['timeout']:3d} | {ms['within_budget']:5d} | {nrmse:>9s} | "
            f"{evals:>9s} | {rt:>8s} | {ms['max_rss_mb']:10.2f}"
        )

    print("\nRun counts")
    print(f"Expected total runs:   {summary['expected_total_runs']}")
    print(f"Completed (ok/unav):   {summary['completed_runs']}")
    print(f"Remaining runs:        {summary['remaining_runs']}")
    print(f"Total CSV rows:        {summary['total_csv_rows']}")
    print(f"Generation records:    {summary['generation_records_written']}")
    print(f"Successful:            {summary['successful_runs']}")
    print(f"Within budget:         {summary['within_budget_runs']}")
    print(f"Within ±5% budget:     {summary['within_5pct_budget_runs']}")
    print(f"Failed:                {summary['failed_runs']}")
    print(f"Timed out:             {summary['timed_out_runs']}")
    print(f"Unavailable:           {summary['unavailable_runs']}")


# ---------------------------------------------------------------------
# Persistent isolated worker process
# ---------------------------------------------------------------------

def _execute_one_task(task):
    """Run one method task with fresh data, fresh model, and reset RNG state."""
    (
        benchmark,
        equation,
        sigma,
        seed,
        method_name,
        variable_dimensions,
        subset_limit,
        budget,
    ) = task

    noise_std = None
    subset_size = 0
    data = X_train = y_train_fit = X_val = y_val = X_test = y_test = None
    X_search = y_search = methods = model = None

    try:
        # Fully reset random state before each task so workers never leak RNG state.
        random.seed(seed)
        np.random.seed(seed)

        data = load_problem(
            equation,
            sigma=sigma,
            seed=seed,
            benchmark=benchmark,
        )

        X_train, _ = data["train"]
        y_train_fit = data["noisy_train_targets"]
        X_val, y_val = data["validation"]
        X_test, y_test = data["test"]

        noise_std = float(data["noise_std"])
        subset_size = min(subset_limit, len(y_train_fit))

        # Identical training subset indices across all noise levels for (eq, seed).
        rng = np.random.default_rng(seed)
        indices = np.sort(
            rng.choice(len(y_train_fit), size=subset_size, replace=False)
        )

        X_search = np.array(X_train[indices], dtype=float, copy=True)
        y_search = np.array(y_train_fit[indices], dtype=float, copy=True)

        if len(variable_dimensions) != X_search.shape[1]:
            raise ValueError(
                "Dimension metadata does not match the number of input columns."
            )

        methods = create_methods(seed, variable_dimensions, budget)
        model = methods[method_name]

        result = evaluate_baseline(
            name=method_name,
            model=model,
            X_train=X_search,
            y_train=y_search,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            max_evaluations=budget,
        )

        identity = {
            "benchmark": benchmark,
            "equation": equation,
            "noise_sigma": float(sigma),
            "noise_std": noise_std,
            "seed": int(seed),
            "training_samples": int(subset_size),
        }
        result.update(identity)

        generation_records = get_generation_records(model, identity, method_name)

        return {
            "result": result,
            "generation_records": generation_records,
        }

    except Exception as exc:
        failed = make_failed_row(
            method_name,
            repr(exc),
            benchmark,
            equation,
            sigma,
            noise_std,
            seed,
            subset_size,
            status="failed",
        )
        return {
            "result": failed,
            "generation_records": [],
        }

    finally:
        # Release all per-task references so memory does not accumulate across tasks.
        del data, X_train, y_train_fit, X_val, y_val, X_test, y_test
        del X_search, y_search, methods, model
        gc.collect()


def persistent_worker_loop(cmd_conn, res_conn):
    """Long-lived isolated worker processing tasks sequentially until shutdown."""
    try:
        os.setsid()
    except OSError:
        pass

    proc = psutil.Process()
    tasks_done = 0

    try:
        while True:
            try:
                message = cmd_conn.recv()
            except EOFError:
                break

            if message is None:
                break

            task = message
            payload = _execute_one_task(task)
            tasks_done += 1

            try:
                worker_rss_mb = round(
                    proc.memory_info().rss / (1024 * 1024), 2
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                worker_rss_mb = None

            payload["worker_pid"] = os.getpid()
            payload["worker_tasks_done"] = tasks_done
            payload["worker_rss_mb"] = worker_rss_mb

            res_conn.send(payload)
    finally:
        cmd_conn.close()
        res_conn.close()


def spawn_persistent_worker(ctx):
    """Start one persistent worker process and return its control dictionary."""
    cmd_recv, cmd_send = ctx.Pipe(duplex=False)
    res_recv, res_send = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=persistent_worker_loop,
        args=(cmd_recv, res_send),
    )
    process.start()
    cmd_recv.close()
    res_send.close()
    return {
        "process": process,
        "cmd_conn": cmd_send,
        "res_conn": res_recv,
        "tasks_done": 0,
        "current_task": None,
        "started_at": None,
    }


def stop_worker(worker, force=False):
    """Cleanly stop (or kill on timeout/crash) a persistent worker process."""
    process = worker["process"]
    cmd_conn = worker["cmd_conn"]
    res_conn = worker["res_conn"]

    if not force and process.is_alive():
        try:
            cmd_conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        process.join(timeout=5)

    if process.is_alive():
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            process.terminate()
        process.join(timeout=5)

    if process.is_alive():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            process.kill()
        process.join(timeout=5)

    for conn in (cmd_conn, res_conn):
        try:
            conn.close()
        except OSError:
            pass


# ---------------------------------------------------------------------
# Phase scheduler
# ---------------------------------------------------------------------

def run_task_phase(
    phase_name,
    phase_tasks,
    max_workers,
    worker_max_tasks,
    timeout_seconds,
    record_callback,
    stop_limit_reached,
):
    """Run one phase of tasks across a pool of persistent spawned workers."""
    if not phase_tasks or stop_limit_reached():
        return

    print(
        f"\n--- Phase: {phase_name} | tasks={len(phase_tasks)} | "
        f"workers={max_workers} | restart_every={worker_max_tasks} ---",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    workers = []
    task_idx = 0

    def assign_task(worker, task):
        worker["cmd_conn"].send(task)
        worker["current_task"] = task
        worker["started_at"] = time.monotonic()

    try:
        while task_idx < len(phase_tasks) or any(w["current_task"] is not None for w in workers):
            # Spawn idle workers up to max_workers while tasks remain.
            while (
                not stop_limit_reached()
                and task_idx < len(phase_tasks)
                and len(workers) < max_workers
            ):
                workers.append(spawn_persistent_worker(ctx))

            # Assign pending tasks to idle workers.
            for worker in workers:
                if (
                    not stop_limit_reached()
                    and worker["current_task"] is None
                    and task_idx < len(phase_tasks)
                ):
                    task = phase_tasks[task_idx]
                    task_idx += 1
                    try:
                        assign_task(worker, task)
                    except (BrokenPipeError, OSError) as exc:
                        benchmark, equation, sigma, seed, method_name = task[:5]
                        stop_worker(worker, force=True)
                        workers.remove(worker)
                        failed = make_failed_row(
                            method_name,
                            f"Failed to send task to worker: {exc!r}",
                            benchmark,
                            equation,
                            sigma,
                            None,
                            seed,
                            None,
                            status="failed",
                        )
                        record_callback({
                            "result": failed,
                            "generation_records": [],
                        })
                        break

            busy_workers = [w for w in workers if w["current_task"] is not None]
            if not busy_workers:
                if stop_limit_reached() or task_idx >= len(phase_tasks):
                    break
                continue

            # Wait up to 0.05s for ANY busy worker pipe to become readable.
            wait_map = {w["res_conn"]: w for w in busy_workers}
            ready_conns = mp_conn.wait(list(wait_map.keys()), timeout=0.05)
            ready_workers = {id(wait_map[c]) for c in ready_conns}

            to_remove = []
            for worker in busy_workers:
                task = worker["current_task"]
                benchmark, equation, sigma, seed, method_name = task[:5]
                elapsed = time.monotonic() - worker["started_at"]

                if id(worker) in ready_workers:
                    try:
                        payload = worker["res_conn"].recv()
                        worker["current_task"] = None
          
          
                        worker["started_at"] = None
                        worker["tasks_done"] += 1
                        record_callback(payload)

                        # Periodic restart for memory hygiene.
                        if worker["tasks_done"] >= worker_max_tasks:
                            stop_worker(worker, force=False)
                            to_remove.append(worker)
                    except (EOFError, OSError) as exc:
                        worker["current_task"] = None
                        stop_worker(worker, force=True)
                        to_remove.append(worker)
                        failed = make_failed_row(
                            method_name,
                            f"Worker result could not be received: {exc!r}",
                            benchmark,
                            equation,
                            sigma,
                            None,
                            seed,
                            None,
                            status="failed",
                        )
                        record_callback({
                            "result": failed,
                            "generation_records": [],
                        })
                    continue

                if elapsed > timeout_seconds:
                    print(
                        f"\nTIMEOUT: {benchmark}/{equation}, sigma={sigma}, "
                        f"seed={seed}, method={method_name}",
                        flush=True,
                    )
                    worker["current_task"] = None
                    stop_worker(worker, force=True)
                    to_remove.append(worker)
                    timeout_row = make_failed_row(
                        method_name,
                        f"Timed out after {timeout_seconds} seconds.",
                        benchmark,
                        equation,
                        sigma,
                        None,
                        seed,
                        None,
                        status="timeout",
                    )
                    record_callback({
                        "result": timeout_row,
                        "generation_records": [],
                    })
                    continue

                if not worker["process"].is_alive():
                    exit_code = worker["process"].exitcode
                    worker["current_task"] = None
                    stop_worker(worker, force=True)
                    to_remove.append(worker)
                    failed = make_failed_row(
                        method_name,
                        f"Worker exited unexpectedly with code {exit_code}.",
                        benchmark,
                        equation,
                        sigma,
                        None,
                        seed,
                        None,
                        status="failed",
                    )
                    record_callback({
                        "result": failed,
                        "generation_records": [],
                    })

            for worker in to_remove:
                if worker in workers:
                    workers.remove(worker)

    finally:
        for worker in workers:
            stop_worker(worker, force=(worker["current_task"] is not None))


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run resumable symbolic regression benchmarks with persistent workers."
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=["feynman", "nguyen"],
        default=["feynman", "nguyen"],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(range(30)),
        help="Random seeds. Default: 0 through 29.",
    )
    parser.add_argument(
        "--sigmas",
        nargs="+",
        type=float,
        default=[0.0, 0.01, 0.05],
        help="Training noise levels.",
    )
    parser.add_argument(
        "--pilot-equations",
        type=int,
        default=None,
        help="Run only the first N equations per dataset.",
    )
    parser.add_argument(
        "--equations",
        nargs="+",
        default=None,
        help="Explicit IDs, e.g. feynman/I.10.7 nguyen/Nguyen-1.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_NAMES,
        default=None,
        help="Optional subset of methods (default: all 5).",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=1000000,
        help="Maximum training examples. Large value uses the full training split.",
    )
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1 for RAM safety).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=1800,
        help="Maximum runtime per individual method.",
    )
    parser.add_argument(
        "--worker-max-tasks",
        type=int,
        default=200,
        help="Restart non-PySR persistent workers after this many tasks.",
    )
    parser.add_argument(
        "--pysr-worker-max-tasks",
        type=int,
        default=100,
        help="Restart PySR persistent workers after this many tasks.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=50,
        help="Update lightweight baseline_results.json every N newly recorded runs.",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Optional limit on new runs executed in this invocation (for pilot/resume tests).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "full_baseline_benchmark"),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore previous results and overwrite output files.",
    )

    args = parser.parse_args()

    if min(
        args.subset_size,
        args.budget,
        args.max_workers,
        args.timeout_seconds,
        args.worker_max_tasks,
        args.pysr_worker_max_tasks,
        args.checkpoint_interval,
    ) < 1:
        parser.error(
            "Numeric parameters (subset-size, budget, workers, timeout, "
            "worker-max-tasks, checkpoint-interval) must be positive."
        )

    if args.max_runs is not None and args.max_runs < 1:
        parser.error("max-runs must be positive.")

    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be non-empty and unique.")

    if (
        not args.sigmas
        or any(sigma < 0 for sigma in args.sigmas)
        or len(set(args.sigmas)) != len(args.sigmas)
    ):
        parser.error("Noise levels must be unique and non-negative.")

    if args.pilot_equations is not None and args.pilot_equations < 1:
        parser.error("pilot-equations must be positive.")

    selected_methods = args.methods if args.methods is not None else METHOD_NAMES

    output_dir = Path(args.output_dir)
    csv_path = output_dir / "baseline_results.csv"
    json_path = output_dir / "baseline_results.json"
    generation_csv_path = output_dir / "generation_metrics.csv"

    config = {
        "benchmarks": args.benchmarks,
        "equations": args.equations,
        "seeds": args.seeds,
        "sigmas": args.sigmas,
        "pilot_equations": args.pilot_equations,
        "training_subset_size": args.subset_size,
        "evaluation_budget_per_method": args.budget,
        "methods": selected_methods,
        "max_workers": args.max_workers,
        "timeout_seconds": args.timeout_seconds,
        "worker_max_tasks": args.worker_max_tasks,
        "pysr_worker_max_tasks": args.pysr_worker_max_tasks,
        "training_noise_only": True,
        "validation_and_test_noise": 0.0,
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.no_resume:
        for p in (csv_path, json_path, generation_csv_path):
            if p.exists():
                p.unlink()
    elif json_path.exists():
        with json_path.open(encoding="utf-8") as f:
            previous_meta = json.load(f)
        # Allow resuming with identical scientific config; ignore operational knobs
        # only if exact config matches.
        if previous_meta.get("configuration") != config:
            parser.error(
                "Existing result configuration differs from this run. "
                "Use the same arguments to resume or choose a new output directory."
            )

    ensure_csv_header(csv_path, MAIN_FIELDS)
    ensure_csv_header(generation_csv_path, GENERATION_FIELDS)

    (
        completed,
        latest_by_key,
        logged_gen_runs,
        total_csv_rows,
        total_gen_rows,
        skipped_malformed,
    ) = scan_existing_results(csv_path, generation_csv_path, args.budget)

    if completed or total_csv_rows:
        print(
            f"Resumed: {len(completed)} completed runs, "
            f"{total_csv_rows} CSV rows, {total_gen_rows} generation rows."
        )
    if skipped_malformed:
        print(f"Warning: skipped {skipped_malformed} malformed trailing row(s).")

    # -------------------------------------------------------------
    # Build equation worklist
    # -------------------------------------------------------------

    if args.equations is not None:
        worklist_by_benchmark = {}
        for spec in args.equations:
            if "/" not in spec:
                parser.error(
                    f"Invalid equation '{spec}'. Use benchmark/equation."
                )
            benchmark, equation = spec.split("/", 1)
            if benchmark not in ("feynman", "nguyen"):
                parser.error(f"Unknown benchmark in '{spec}'.")
            worklist_by_benchmark.setdefault(benchmark, []).append(equation)

        for benchmark, equations in worklist_by_benchmark.items():
            if len(equations) != len(set(equations)):
                parser.error(f"Duplicate equation IDs in {benchmark}.")
    else:
        worklist_by_benchmark = {benchmark: None for benchmark in args.benchmarks}

    # Separate Python tasks from PySR tasks so Julia is booted only in its own
    # phase and its memory is completely freed before/after Python-only phases.
    python_tasks = []
    pysr_tasks = []
    expected_total = 0

    for benchmark, requested_equations in worklist_by_benchmark.items():
        print(f"\nDiscovering {benchmark} equations...")
        available = discover_equations(benchmark)
        dimensions = load_dimensions(benchmark)

        if requested_equations is not None:
            missing = [
                eq
                for eq in requested_equations
                if eq not in available or eq not in dimensions
            ]
            if missing:
                parser.error(
                    f"Unknown {benchmark} equation(s) or missing dimensions: {missing}"
                )
            equations = requested_equations
        else:
            equations = available
            if args.pilot_equations is not None:
                equations = equations[:args.pilot_equations]

        print(f"Selected {len(equations)} equations.")
        expected_total += (
            len(equations)
            * len(args.sigmas)
            * len(args.seeds)
            * len(selected_methods)
        )

        for equation in equations:
            variable_dimensions = get_variable_dimensions(dimensions, equation)
            for sigma in args.sigmas:
                for method_name in selected_methods:
                    for seed in args.seeds:
                        key = (
                            benchmark,
                            equation,
                            round(float(sigma), 12),
                            int(seed),
                            method_name,
                        )
                        if key in completed:
                            continue

                        task = (
                            benchmark,
                            equation,
                            float(sigma),
                            int(seed),
                            method_name,
                            variable_dimensions,
                            args.subset_size,
                            args.budget,
                        )
                        if method_name == "PySR":
                            pysr_tasks.append(task)
                        else:
                            python_tasks.append(task)

    total_pending = len(python_tasks) + len(pysr_tasks)
    print("\n" + "=" * 85)
    print("INCREMENTAL PERSISTENT-WORKER FULL BENCHMARK")
    print("=" * 85)
    print(f"Expected total runs:    {expected_total}")
    print(f"Already completed:      {len(completed)}")
    print(f"Pending runs:           {total_pending} (Python={len(python_tasks)}, PySR={len(pysr_tasks)})")
    print(f"Workers:                {args.max_workers}")
    print(f"Worker restart (Py/SR): {args.worker_max_tasks} / {args.pysr_worker_max_tasks} tasks")
    print(f"Timeout per method:     {args.timeout_seconds} seconds")
    print(f"Evaluation budget:      {args.budget}")
    print(f"Training subset cap:    {args.subset_size}")
    print(f"Checkpoint interval:    every {args.checkpoint_interval} runs")
    if args.max_runs is not None:
        print(f"Max runs this session:  {args.max_runs}")
    print("=" * 85)

    # Open CSV files in append mode for the duration of this session (O(1) RAM).
    gen_file = generation_csv_path.open("a", newline="", encoding="utf-8")
    csv_file = csv_path.open("a", newline="", encoding="utf-8")

    session_recorded = 0
    interrupted = False

    def write_checkpoint():
        summary = build_checkpoint_summary(
            config=config,
            expected_total=expected_total,
            completed=completed,
            latest_by_key=latest_by_key,
            total_csv_rows=total_csv_rows,
            total_gen_rows=total_gen_rows,
            csv_path=csv_path,
            generation_csv_path=generation_csv_path,
            budget=args.budget,
        )
        save_checkpoint_json(json_path, summary)
        return summary

    def record_result(payload):
        nonlocal total_csv_rows, total_gen_rows, session_recorded

        result = payload["result"]
        key = make_run_key(result)
        status = result.get("status")

        # Never duplicate an already completed run.
        if key in completed and status in ("success", "unavailable"):
            return

        # 1. Append generation records FIRST (deduplicated per run key).
        gen_records = payload.get("generation_records") or []
        if gen_records and key not in logged_gen_runs:
            gen_chunk = _format_csv_lines(gen_records, GENERATION_FIELDS)
            gen_file.write(gen_chunk)
            gen_file.flush()
            logged_gen_runs.add(key)
            total_gen_rows += len(gen_records)

        # 2. Append main result row SECOND (always retain failed and timeout rows).
        csv_file.write(_format_csv_line(result, MAIN_FIELDS))
        csv_file.flush()
        total_csv_rows += 1
        session_recorded += 1

        latest_by_key[key] = _extract_compact_summary(result, args.budget)
        if status in ("success", "unavailable"):
            completed.add(key)

        w_pid = payload.get("worker_pid", "-")
        w_n = payload.get("worker_tasks_done", "-")
        w_rss = payload.get("worker_rss_mb")
        rss_str = f"{w_rss:.1f}MB" if w_rss is not None else "-"
        print(
            f"[{len(completed)}/{expected_total}] {result['benchmark']}/{result['equation']} | "
            f"sigma={result['noise_sigma']} | seed={result['seed']} | "
            f"{result['method']} | status={status} | "
            f"evals={result.get('total_evaluations')} | "
            f"nrmse={result.get('test_nrmse')} | "
            f"worker={w_pid}#{w_n} ({rss_str})",
            flush=True,
        )
        if result.get("error"):
            print(f"  Error: {result['error']}", flush=True)

        if session_recorded % args.checkpoint_interval == 0:
            write_checkpoint()

    def stop_limit_reached():
        return args.max_runs is not None and session_recorded >= args.max_runs

    try:
        # Phase 1: Pure-Python / C baselines (low memory footprint).
        run_task_phase(
            phase_name="Python baselines (Standard GP, Parsimony, Full VRC-GP, gplearn)",
            phase_tasks=python_tasks,
            max_workers=args.max_workers,
            worker_max_tasks=args.worker_max_tasks,
            timeout_seconds=args.timeout_seconds,
            record_callback=record_result,
            stop_limit_reached=stop_limit_reached,
        )

        # Phase 2: PySR (boots Julia once per persistent worker lifetime).
        run_task_phase(
            phase_name="PySR (persistent Julia worker)",
            phase_tasks=pysr_tasks,
            max_workers=args.max_workers,
            worker_max_tasks=args.pysr_worker_max_tasks,
            timeout_seconds=args.timeout_seconds,
            record_callback=record_result,
            stop_limit_reached=stop_limit_reached,
        )
    except KeyboardInterrupt:
        interrupted = True
        print(
            "\nInterruption requested. Active workers stopped; "
            "completed rows are already flushed to disk.",
            flush=True,
        )
    finally:
        gen_file.flush()
        gen_file.close()
        csv_file.flush()
        csv_file.close()
        summary = write_checkpoint()

    print_summary(summary)
    print(f"\nNew rows written this session: {session_recorded}")
    if interrupted:
        print("Session status: INTERRUPTED (safe to resume with identical command)")
    elif args.max_runs is not None and summary["remaining_runs"] > 0:
        print("Session status: PAUSED AT --max-runs (safe to resume with identical command)")
    else:
        print("Session status: COMPLETE")

    print("\nResults saved:")
    print(f"Main CSV:       {csv_path}")
    print(f"Checkpoint JSON:{json_path}")
    print(f"Generation CSV: {generation_csv_path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
