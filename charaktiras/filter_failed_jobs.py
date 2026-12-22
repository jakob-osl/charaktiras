#!/usr/bin/env python3
"""Create a reduced run folder containing only jobs whose results failed."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Set

from .io import read_jsonl, write_json

DEFAULT_FAILED_STATUSES = {"invalid", "error"}


def _normalize_statuses(statuses: Optional[Iterable[str]]) -> Set[str]:
    if statuses is None:
        return set(DEFAULT_FAILED_STATUSES)
    return {status.strip().lower() for status in statuses if status and status.strip()}


def find_failed_job_ids(results_path: Path, statuses: Optional[Iterable[str]] = None) -> set[str]:
    failed_statuses = _normalize_statuses(statuses)
    failed_job_ids: set[str] = set()
    for record in read_jsonl(results_path):
        if not isinstance(record, dict):
            continue
        status = str(record.get("status", "")).strip().lower()
        job_id = record.get("job_id")
        if status in failed_statuses and job_id:
            failed_job_ids.add(str(job_id))
    return failed_job_ids


def extract_failed_jobs(
    run_dir: Path,
    output_dir: Optional[Path] = None,
    *,
    statuses: Optional[Iterable[str]] = None,
) -> Path:
    run_dir = Path(run_dir).resolve()
    jobs_path = run_dir / "jobs.jsonl"
    results_path = run_dir / "results.jsonl"

    if not jobs_path.exists():
        raise FileNotFoundError(f"Jobs file not found: {jobs_path}")
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    all_jobs = list(read_jsonl(jobs_path))
    failed_statuses = _normalize_statuses(statuses)
    failed_ids = find_failed_job_ids(results_path, failed_statuses)
    selected_jobs = [job for job in all_jobs if str(job.get("job_id", "")) in failed_ids]

    if output_dir is None:
        base = run_dir.parent
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = base / f"{run_dir.name}_failed_jobs_{stamp}"
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=False)

    with (output_dir / "jobs.jsonl").open("w", encoding="utf-8") as handle:
        for job in selected_jobs:
            handle.write(json.dumps(job, ensure_ascii=False))
            handle.write("\n")

    manifest = {
        "source_run_dir": str(run_dir),
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "status_filter": sorted(failed_statuses),
        "total_jobs_in_source": len(all_jobs),
        "failed_jobs_written": len(selected_jobs),
        "files": {
            "jobs": "jobs.jsonl",
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a new run folder containing only jobs whose results are marked failed."
    )
    parser.add_argument("--run-dir", required=True, help="Path to the source run directory (must contain jobs.jsonl and results.jsonl)")
    parser.add_argument("--output-dir", help="Destination directory for the extracted failed-job run. Defaults to a sibling folder named after the source run.")
    parser.add_argument(
        "--status",
        dest="statuses",
        action="append",
        default=None,
        help="Result status to count as failed. Repeat to include multiple statuses. Defaults to invalid,error.",
    )
    args = parser.parse_args()

    output_dir = extract_failed_jobs(
        Path(args.run_dir),
        output_dir=Path(args.output_dir) if args.output_dir else None,
        statuses=args.statuses,
    )
    print(f"Wrote {len(list(read_jsonl(output_dir / 'jobs.jsonl')))} failed jobs to: {output_dir}")


if __name__ == "__main__":
    main()
