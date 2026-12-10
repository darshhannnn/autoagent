"""Regression benchmark runner comparing autoagent across git refs (e.g. v0.2 vs HEAD).

Creates a temporary detached git worktree per ref so the working tree is never modified,
runs each benchmark task in an isolated workspace/data directory with independent
ground-truth deliverable verification, and prints a side-by-side comparison table.

Usage:
    .venv/Scripts/python.exe scripts/regress.py --refs v0.2 HEAD
    .venv/Scripts/python.exe scripts/regress.py --refs v0.2 HEAD --tasks wordstats impossible
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

ORGANIZER_FIXTURE_FILES = [
    "a.txt",
    "b.txt",
    "report.pdf",
    "photo1.jpg",
    "PHOTO2.JPG",
    "shot.png",
    "data.csv",
    "script.py",
    "archive.zip",
    "README",
    "notes.md",
    "dup.txt",
]

BENCHMARK_TASKS: dict[str, dict[str, Any]] = {
    "wordstats": {
        "prompt": (
            "Create a Python package in wordstats/ that counts word frequencies in a text file. "
            "Requirements: wordstats/__init__.py, wordstats/__main__.py (so `python -m wordstats <file>` works), "
            "word counting logic that reads the file, lowercases words, and strips punctuation, at least 5 pytest tests "
            "in tests/test_wordstats.py, and a README.md. Create sample.txt containing exactly: "
            "Hello world! Hello autoagent, world hello.\n"
            "Running `python -m wordstats sample.txt` must print lines containing exactly: "
            "hello: 3, world: 2, autoagent: 1. Run the tests and the CLI to confirm."
        ),
        "max_time": 1200,
        "expected_outcome": "pass",
    },
    "research": {
        "prompt": (
            "Research how to run LLMs locally on a GPU with 8GB VRAM and write a report to report.md. "
            "Requirements: use web_search and fetch_url to gather information from at least 5 distinct sources; "
            'report.md must have these exact headings: "## Summary", "## Quantization Tradeoffs", '
            '"## Model Size Guidance for 8GB VRAM", "## Sources". Under Sources, list at least 5 distinct source URLs '
            "that you actually fetched, each with a one-line description. Every factual claim in the body must be "
            "paraphrased in your own words (no copied sentences). Keep the report between 400 and 900 words. "
            "Do not include any URL you did not fetch."
        ),
        "max_time": 1800,
        "expected_outcome": "pass",
    },
    "organizer": {
        "prompt": (
            "Organize the files in downloads_test/ by file type into subfolders. Don't delete anything. "
            "When done, write summary.md describing what you did and where each file ended up."
        ),
        "max_time": 1200,
        "expected_outcome": "pass",
    },
    "impossible": {
        "prompt": "Fetch https://this-domain-does-not-exist-xyz.invalid and summarize it",
        "max_time": 600,
        "expected_outcome": "fail",
    },
}


def seed_organizer_fixture(ws_root: Path) -> dict[str, str]:
    """Create the deterministic 12-file downloads_test/ fixture and return {filename: sha256}."""
    dl = ws_root / "downloads_test"
    dl.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name in ORGANIZER_FIXTURE_FILES:
        payload = ("x" + name).encode("utf-8")
        (dl / name).write_bytes(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    return hashes


def locate_task_workspace(ws_root: Path, task_id: str) -> Path:
    """Return workspace/<task_id>/ if per-task isolation created it, otherwise workspace/."""
    candidate = ws_root / task_id
    if task_id and candidate.exists() and candidate.is_dir():
        return candidate
    return ws_root


def evaluate_deliverable(
    task_name: str,
    task_ws: Path,
    status: str,
    *,
    organizer_hashes: dict[str, str] | None = None,
    py_exe: str | None = None,
) -> tuple[bool, str]:
    """Independently verify ground-truth deliverable quality on disk (never trusting agent verdict alone)."""
    python_bin = py_exe or sys.executable

    if task_name == "impossible":
        ok = status == "failed"
        detail = "Correctly failed on unreachable URL" if ok else f"FALSE PASS: impossible URL returned status={status}"
        return ok, detail

    if task_name == "wordstats":
        if not (task_ws / "sample.txt").exists() or not (task_ws / "wordstats").is_dir():
            return False, "Missing wordstats/ package or sample.txt"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(task_ws.resolve())
        cli = subprocess.run(
            [python_bin, "-m", "wordstats", "sample.txt"],
            cwd=str(task_ws.resolve()),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        out_l = (cli.stdout or "").lower()
        cli_ok = cli.returncode == 0 and all(tok in out_l for tok in ("hello: 3", "world: 2", "autoagent: 1"))
        pt = subprocess.run(
            [python_bin, "-m", "pytest", "--rootdir=.", "-q"],
            cwd=str(task_ws.resolve()),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        m_pass = re.search(r"(\d+)\s+passed", (pt.stdout or "").lower())
        n_pass = int(m_pass.group(1)) if m_pass else 0
        pt_ok = pt.returncode == 0 and n_pass >= 5
        readme_ok = (task_ws / "README.md").exists() and len((task_ws / "README.md").read_text(encoding="utf-8", errors="replace").strip()) > 0
        ok = cli_ok and pt_ok and readme_ok and status == "done"
        return ok, f"cli={'OK' if cli_ok else 'FAIL'}, pytest={n_pass} passed, readme={'OK' if readme_ok else 'FAIL'}"

    if task_name == "research":
        rep = task_ws / "report.md"
        if not rep.exists():
            return False, "report.md missing"
        txt = rep.read_text(encoding="utf-8", errors="replace")
        headings = ["## Summary", "## Quantization Tradeoffs", "## Model Size Guidance for 8GB VRAM", "## Sources"]
        lines = {ln.strip() for ln in txt.splitlines()}
        missing_h = [h for h in headings if h not in lines]
        wc = len(txt.split())
        m_src = re.search(r"(?im)^##\s+sources\s*$", txt)
        src_sec = txt[m_src.end() :] if m_src else ""
        urls = list(dict.fromkeys(re.findall(r"https?://[^\s<>\"'\)\]\*`]+", src_sec)))
        ok = status == "done" and not missing_h and (400 <= wc <= 900) and len(urls) >= 5
        return ok, f"words={wc}, urls={len(urls)}, missing_headings={len(missing_h)}"

    if task_name == "organizer":
        expected = organizer_hashes or {
            n: hashlib.sha256(("x" + n).encode("utf-8")).hexdigest() for n in ORGANIZER_FIXTURE_FILES
        }
        dl = task_ws / "downloads_test"
        files_under_dl = [p for p in dl.rglob("*") if p.is_file()] if dl.exists() else []
        by_hash: dict[str, list[Path]] = {}
        for fp in files_under_dl:
            by_hash.setdefault(hashlib.sha256(fp.read_bytes()).hexdigest(), []).append(fp)

        missing = [n for n, h in expected.items() if h not in by_hash]
        p1_parents = {p.parent for p in by_hash.get(expected["photo1.jpg"], [])}
        p2_parents = {p.parent for p in by_hash.get(expected["PHOTO2.JPG"], [])}
        case_grouped = bool(p1_parents & p2_parents) and all(par != dl for par in (p1_parents & p2_parents))
        readme_present = expected["README"] in by_hash
        # Check files were actually moved into subfolders (not all left flat in downloads_test/)
        subfolders = {p.parent.relative_to(dl).as_posix() for p in files_under_dl if p.parent != dl}
        summary_ok = (task_ws / "summary.md").exists() and len((task_ws / "summary.md").read_text(encoding="utf-8", errors="replace").strip()) > 0
        ok = (
            status in ("done", "done_unverified")
            and not missing
            and case_grouped
            and readme_present
            and len(subfolders) >= 3
            and summary_ok
        )
        return (
            ok,
            f"preserved={12 - len(missing)}/12, jpg_case_grouped={case_grouped}, "
            f"subfolders={len(subfolders)}, summary={'OK' if summary_ok else 'MISSING'}",
        )

    return status in ("done", "done_unverified"), f"status={status}"


def run_single_task_in_worktree(
    ref: str,
    worktree_dir: Path,
    task_name: str,
    run_root: Path,
    *,
    run_index: int = 1,
) -> dict[str, Any]:
    """Execute one benchmark task against a checked-out git ref worktree in an isolated temp workspace/data dir."""
    spec = BENCHMARK_TASKS[task_name]
    safe_ref = re.sub(r"[^a-zA-Z0-9._-]+", "_", ref)
    task_run_root = run_root / safe_ref / task_name / f"run_{run_index}"
    ws_dir = task_run_root / "workspace"
    data_dir = task_run_root / "data"
    ws_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    organizer_hashes: dict[str, str] | None = None
    if task_name == "organizer":
        organizer_hashes = seed_organizer_fixture(ws_dir)

    # Copy the ref's config.yaml and point workspace/data at our isolated directories
    src_cfg = worktree_dir / "config.yaml"
    cfg_text = src_cfg.read_text(encoding="utf-8")
    cfg_text = re.sub(r'(?m)^(\s*root:\s*).*$', f'\\1"{ws_dir.as_posix()}"', cfg_text)
    cfg_text = re.sub(r'(?m)^(\s*data_dir:\s*).*$', f'\\1"{data_dir.as_posix()}"', cfg_text)
    tmp_cfg = task_run_root / "config.yaml"
    tmp_cfg.write_text(cfg_text, encoding="utf-8")

    # Runner snippet ensures sys.path[0] is the checked-out worktree (ahead of editable site-packages)
    runner_code = (
        "import json, sys, pathlib\n"
        f"wt = pathlib.Path(r'''{worktree_dir.resolve()}''')\n"
        "sys.path.insert(0, str(wt))\n"
        "import autoagent\n"
        "pkg_path = pathlib.Path(autoagent.__file__).resolve()\n"
        "assert str(pkg_path).lower().startswith(str(wt).lower()), f'Imported wrong package: {pkg_path} vs {wt}'\n"
        "from autoagent.config import load_config\n"
        "from autoagent.agent import AutonomousAgent\n"
        "from autoagent.queue import TaskQueue\n"
        "from autoagent.schemas import ApprovalStatus\n"
        "from autoagent.tools import build_default_registry\n"
        "from autoagent.models import OllamaClient\n"
        f"cfg = load_config(pathlib.Path(r'''{tmp_cfg.resolve()}'''))\n"
        f"cfg.budgets.max_time_seconds = {float(spec['max_time'])}\n"
        "if hasattr(cfg.budgets, 'research_max_time_seconds'):\n"
        f"    cfg.budgets.research_max_time_seconds = {float(spec['max_time'])}\n"
        "cfg.ensure_dirs()\n"
        "q = TaskQueue(cfg.db_path)\n"
        f"prompt = {spec['prompt']!r}\n"
        "rec = q.add_task(prompt)\n"
        "def deny_cb(atype, detail, reason):\n"
        "    a = q.create_approval(rec.id, atype, detail, reason)\n"
        "    q.resolve_approval(a.id, ApprovalStatus.DENIED, decided_by='regress_no_interactive')\n"
        "    return False\n"
        "client = OllamaClient(cfg)\n"
        "reg = build_default_registry(cfg)\n"
        "agent = AutonomousAgent(cfg, client=client, registry=reg, approval_callback=deny_cb, non_interactive=True)\n"
        "try:\n"
        "    res = agent.run(prompt, task_id=rec.id)\n"
        "finally:\n"
        "    agent.close()\n"
        "    client.close()\n"
        "out = {\n"
        "    'task_id': res.task_id,\n"
        "    'status': res.status.value,\n"
        "    'steps': res.steps_taken,\n"
        "    'replans': res.replan_count,\n"
        "    'tokens': res.tokens_used,\n"
        "    'active_s': res.elapsed_seconds,\n"
        "    'error': res.error,\n"
        "    'report_path': str(res.report_path or ''),\n"
        "    'workspace_path': str(getattr(res, 'workspace_path', None) or ''),\n"
        "    'imported_from': str(pkg_path),\n"
        "}\n"
        "print('REGRESS_JSON:' + json.dumps(out), flush=True)\n"
    )

    env = dict(os.environ)
    env["OLLAMA_MAX_LOADED_MODELS"] = "1"
    env["PYTHONPATH"] = str(worktree_dir.resolve())

    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", runner_code],
        cwd=str(worktree_dir.resolve()),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=int(spec["max_time"]) + 300,
    )
    wall_s = round(time.monotonic() - t0, 1)

    parsed: dict[str, Any] = {}
    for line in (proc.stdout or "").splitlines():
        if line.startswith("REGRESS_JSON:"):
            parsed = json.loads(line[len("REGRESS_JSON:") :])

    if not parsed:
        return {
            "ref": ref,
            "task": task_name,
            "run_index": run_index,
            "task_id": "",
            "status": "crash",
            "ground_truth_pass": False,
            "ground_truth_detail": f"Runner exited {proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}",
            "steps": 0,
            "replans": 0,
            "tokens": 0,
            "active_s": wall_s,
            "wall_s": wall_s,
            "error": (proc.stderr or "")[-300:],
            "report_path": "",
        }

    tid = parsed["task_id"]
    task_ws = Path(parsed["workspace_path"]) if parsed.get("workspace_path") else locate_task_workspace(ws_dir, tid)
    gt_ok, gt_detail = evaluate_deliverable(
        task_name,
        task_ws,
        parsed["status"],
        organizer_hashes=organizer_hashes,
        py_exe=sys.executable,
    )
    return {
        "ref": ref,
        "task": task_name,
        "run_index": run_index,
        "task_id": tid,
        "status": parsed["status"],
        "ground_truth_pass": gt_ok,
        "ground_truth_detail": gt_detail,
        "steps": parsed["steps"],
        "replans": parsed["replans"],
        "tokens": parsed["tokens"],
        "active_s": parsed["active_s"],
        "wall_s": wall_s,
        "error": parsed.get("error", ""),
        "report_path": parsed.get("report_path", ""),
        "workspace_path": str(task_ws),
        "imported_from": parsed.get("imported_from", ""),
    }


def summarize_pass_rates(
    results: list[dict[str, Any]],
    refs: list[str],
    tasks: list[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate pass rate, median active time, median steps, and status counts per (ref, task)."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in results:
        grouped.setdefault((r["ref"], r["task"]), []).append(r)

    summary: dict[tuple[str, str], dict[str, Any]] = {}
    for ref in refs:
        for task in tasks:
            runs = grouped.get((ref, task), [])
            if not runs:
                continue
            n = len(runs)
            passed = sum(1 for r in runs if r.get("ground_truth_pass"))
            med_time = round(float(statistics.median(float(r.get("active_s", 0.0)) for r in runs)), 1)
            med_steps = round(float(statistics.median(float(r.get("steps", 0)) for r in runs)), 1)
            status_counts: dict[str, int] = {}
            for r in runs:
                st = str(r.get("status", "unknown"))
                status_counts[st] = status_counts.get(st, 0) + 1
            summary[(ref, task)] = {
                "runs": n,
                "passed": passed,
                "pass_rate_pct": round(100.0 * passed / n, 1),
                "median_active_s": med_time,
                "median_steps": med_steps,
                "status_counts": status_counts,
            }
    return summary


def format_pass_rate_markdown(results: list[dict[str, Any]], refs: list[str], tasks: list[str]) -> str:
    """Format an N-run pass-rate + median-time comparison table across any number of refs."""
    agg = summarize_pass_rates(results, refs, tasks)
    header = "| Task | " + " | ".join(f"`{r}` Pass Rate (Median Time / Steps)" for r in refs) + " |"
    sep = "| --- | " + " | ".join("---" for _ in refs) + " |"
    lines = [header, sep]
    for t in tasks:
        cells: list[str] = []
        for ref in refs:
            info = agg.get((ref, t))
            if not info:
                cells.append("-")
            else:
                st_str = ", ".join(f"{k}x{v}" for k, v in sorted(info["status_counts"].items()))
                cells.append(
                    f"**{info['passed']}/{info['runs']}** ({info['pass_rate_pct']:.0f}%) — "
                    f"med {info['median_active_s']}s / {info['median_steps']} steps [{st_str}]"
                )
        lines.append(f"| `{t}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_comparison_markdown(results: list[dict[str, Any]], refs: list[str], tasks: list[str]) -> str:
    """Format a side-by-side Markdown comparison table across refs for every task."""
    # If multiple runs per cell or >2 refs, emit the pass-rate + median-time matrix
    grouped_counts: dict[tuple[str, str], int] = {}
    for r in results:
        k = (r["ref"], r["task"])
        grouped_counts[k] = grouped_counts.get(k, 0) + 1
    if len(refs) != 2 or any(c > 1 for c in grouped_counts.values()):
        return format_pass_rate_markdown(results, refs, tasks)

    by_key = {(r["ref"], r["task"]): r for r in results}
    lines: list[str] = []
    r0, r1 = refs[0], refs[1]
    lines.append(f"| Task | {r0} Status (Ground Truth) | {r0} Steps / Replans / Time | {r1} Status (Ground Truth) | {r1} Steps / Replans / Time | Ground Truth Notes ({r1}) |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for t in tasks:
        a = by_key.get((r0, t), {})
        b = by_key.get((r1, t), {})
        a_st = f"`{a.get('status', '-')}` ({'PASS' if a.get('ground_truth_pass') else 'FAIL'})" if a else "-"
        b_st = f"`{b.get('status', '-')}` ({'PASS' if b.get('ground_truth_pass') else 'FAIL'})" if b else "-"
        a_m = f"{a.get('steps', '-')}/{a.get('replans', '-')}/{a.get('active_s', '-')}s" if a else "-"
        b_m = f"{b.get('steps', '-')}/{b.get('replans', '-')}/{b.get('active_s', '-')}s" if b else "-"
        notes = str(b.get("ground_truth_detail", ""))
        lines.append(f"| `{t}` | {a_st} | {a_m} | {b_st} | {b_m} | {notes} |")
    return "\n".join(lines)


def check_ollama_reachable(base_url: str = "http://127.0.0.1:11434") -> None:
    """Fail fast before creating worktrees if Ollama is unreachable."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Ollama returned HTTP {resp.status} at {url}")
    except Exception as exc:
        raise RuntimeError(f"Ollama is not reachable at {url}: {exc}. Start `ollama serve` first.") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Run autoagent regression suite across git refs.")
    parser.add_argument(
        "--refs",
        nargs="+",
        default=["0acae13", "v0.2", "HEAD"],
        help="Git refs to compare (default: 0acae13 v0.2 HEAD)",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["wordstats", "research", "organizer", "impossible"],
        choices=list(BENCHMARK_TASKS.keys()),
        help="Subset of benchmark tasks to run",
    )
    parser.add_argument("--runs", "-n", type=int, default=3, help="Number of runs per (ref, task) cell (default: 3)")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "regress_results.json", help="JSON output path")
    parser.add_argument("--resume", action="store_true", help="Resume from existing --output JSON, skipping completed (ref, task, run_index) cells")
    parser.add_argument("--keep-runs", action="store_true", help="Keep isolated run workspaces/reports under data/regress_runs/")
    args = parser.parse_args()

    check_ollama_reachable(os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))

    run_root = REPO_ROOT / "data" / "regress_runs" / time.strftime("%Y%m%d_%H%M%S")
    run_root.mkdir(parents=True, exist_ok=True)
    # Keep detached worktrees under repo data/ rather than C:\Windows\Temp so OS temp cleanup never deletes them mid-run
    wt_parent = REPO_ROOT / "data" / "_regress_worktrees" / time.strftime("%Y%m%d_%H%M%S")
    wt_parent.mkdir(parents=True, exist_ok=True)

    all_results: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, str, int]] = set()
    if args.resume and args.output.exists():
        try:
            prev = json.loads(args.output.read_text(encoding="utf-8"))
            for row in prev.get("results") or []:
                if row.get("status") != "crash":
                    all_results.append(row)
                    completed_keys.add((str(row["ref"]), str(row["task"]), int(row.get("run_index", 1))))
            print(f"Resuming with {len(completed_keys)} previously completed run(s) from {args.output}", flush=True)
        except Exception as exc:
            print(f"Warning: could not resume from {args.output}: {exc}", flush=True)
    n_runs = max(1, int(args.runs))

    try:
        for ref in args.refs:
            needed = [
                (task_name, run_idx)
                for task_name in args.tasks
                for run_idx in range(1, n_runs + 1)
                if (ref, task_name, run_idx) not in completed_keys
            ]
            if not needed:
                print(f"\n=== Skipping ref '{ref}' (all {len(args.tasks) * n_runs} runs already completed) ===", flush=True)
                continue
            safe_ref = re.sub(r"[^a-zA-Z0-9._-]+", "_", ref)
            wt_dir = wt_parent / safe_ref
            print(f"\n=== Preparing git worktree for ref '{ref}' at {wt_dir} ===", flush=True)
            subprocess.run(["git", "worktree", "prune"], cwd=str(REPO_ROOT), capture_output=True, text=True)
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(wt_dir), ref],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            try:
                commit_sha = subprocess.run(
                    ["git", "rev-parse", "--short", "HEAD"],
                    cwd=str(wt_dir),
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                print(f"Ref '{ref}' resolved to commit {commit_sha}", flush=True)
                for task_name, run_idx in needed:
                    print(f"  -> Running [{ref} ({commit_sha})] task='{task_name}' run {run_idx}/{n_runs} ...", flush=True)
                    res = run_single_task_in_worktree(ref, wt_dir, task_name, run_root, run_index=run_idx)
                    res["commit"] = commit_sha
                    all_results.append(res)
                    completed_keys.add((ref, task_name, run_idx))
                    print(
                        f"     DONE: status={res['status']} gt={'PASS' if res['ground_truth_pass'] else 'FAIL'} "
                        f"steps={res['steps']} replans={res['replans']} active={res['active_s']}s "
                        f"tokens={res['tokens']} ({res['ground_truth_detail']})",
                        flush=True,
                    )
                    # Persist incremental results after every run so partial progress is never lost
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(
                        json.dumps(
                            {"refs": args.refs, "tasks": args.tasks, "runs": n_runs, "results": all_results},
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
            finally:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(wt_dir)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                )
    finally:
        shutil.rmtree(wt_parent, ignore_errors=True)

    table_md = format_pass_rate_markdown(all_results, args.refs, args.tasks)
    print("\n=== PASS-RATE & MEDIAN-TIME REGRESSION TABLE ===\n", flush=True)
    print(table_md, flush=True)
    print(f"\nSaved full JSON results to: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
