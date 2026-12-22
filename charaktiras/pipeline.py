# Prepare persona generation jobsrun them through the configured backends, and save validated results.

import json
import numpy as np
import random
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai.types.chat import ChatCompletionMessageParam

from .backends import build_backend
from .isced import ISCEDSampler
from .snippets import SnippetSampler, normalize_isced_code
from .loader import load_countries, get_random_country
from .grades import generate_correlated_grades, load_grade_pmf
from .prompt import build_user_prompt
from .schema import validate_persona
from .api import parse_markdown_json
from .io import append_jsonl, load_system_prompt, read_json, read_jsonl, write_json
from .timer import start as startt, end


PIPELINE_VERSION = "manifest-v1"


class PersonaGenerationPipeline:
    def __init__(self, config):
        self.config = config
        self.base_path = Path(__file__).parent.parent
        self.system_prompt: str = load_system_prompt(self.base_path / self.config.get("paths.system_prompt"))
        self.countries: List[str] = load_countries(self.base_path / self.config.get("paths.countries_file"))
        self.isced_sampler = ISCEDSampler(self.base_path / self.config.get("paths.isced_distribution_csv"))
        snippet_csv = self.config.get("paths.isced_csv") or self.config.get("paths.snippets_by_isced_csv")
        self.snippet_sampler = SnippetSampler(self.base_path / snippet_csv, use_scores=False)

    @staticmethod
    def utc_now() -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    def prepare(self) -> Path:
        """
        Pre-sample all generation jobs and persist them in a run directory.
        """
        run_id = self.config.get("output.run_id") or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        run_dir = self.output_root() / run_id
        manifest_path = run_dir / "manifest.json"
        jobs_path = run_dir / "jobs.jsonl"

        if jobs_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing jobs file: {jobs_path}")

        self.validate_prepare_inputs()

        random_seed = self.effective_random_seed()
        random.seed(random_seed)
        np.random.seed(random_seed)

        startt("Prepare jobs")
        samples = self.prepare_samples()
        grades = self.generate_grades(len(samples), seed=random_seed)
        backend_ids = self.assign_backends(len(samples))
        backend_configs = self.backend_configs()

        run_dir.mkdir(parents=True, exist_ok=False)
        jobs = []
        fixed_isced_code = self.config.get("generation.isced_code")
        for idx, sample in enumerate(samples):
            country = sample["country"] if sample["country"] else get_random_country(self.countries)
            isced_code = str(fixed_isced_code) if fixed_isced_code else str(self.isced_sampler.sample_isced(country))
            backend_id = backend_ids[idx]
            backend_config = backend_configs[backend_id]
            job = {
                "job_id": f"job_{idx + 1:06d}",
                "sample_index": idx,
                "country": country,
                "isced_code": isced_code,
                "source_snippet": self.snippet_sampler.sample(isced_code=isced_code),
                "grade_row": grades[idx],
                "verb": random.choice(self.config.get("generation.verbs", ["read"])),
                "backend_id": backend_id,
                "model": backend_config["model"],
            }
            jobs.append(job)

        with jobs_path.open("w", encoding="utf-8") as f:
            for job in jobs:
                f.write(json.dumps(job, ensure_ascii=False))
                f.write("\n")

        backend_counts = {}
        for backend_id in backend_ids:
            backend_counts[backend_id] = backend_counts.get(backend_id, 0) + 1

        manifest = {
            "run_id": run_id,
            "created_at": self.utc_now(),
            "pipeline_version": self.config.get("metadata.pipeline_version", PIPELINE_VERSION),
            "prompt_version": self.config.get("metadata.prompt_version", "prompt-v1"),
            "random_seed": random_seed,
            "total_jobs": len(jobs),
            "backend_counts": backend_counts,
            "backends": backend_configs,
            "paths": self.config.get("paths", {}),
            "config": self.config.to_dict(),
            "files": {
                "jobs": "jobs.jsonl",
                "results": "results.jsonl",
            },
        }
        write_json(manifest_path, manifest)
        end("Prepare jobs")

        print(f"Prepared {len(jobs)} jobs in: {run_dir}")
        print(f"Backend split: {backend_counts}")
        return run_dir

    def run(self, backend_id: Optional[str] = None) -> Path:
        """
        Convenience path: prepare a new run, then execute it.
        """
        run_dir = self.prepare()
        self.run_existing(run_dir, backend_id=backend_id)
        return run_dir

    def run_existing(self, run_dir: Path, backend_id: Optional[str] = None) -> None:
        """
        Execute all jobs in a prepared run directory, skipping recorded results.
        """
        run_dir = run_dir.resolve()
        manifest = read_json(run_dir / "manifest.json")
        jobs = list(read_jsonl(run_dir / manifest["files"]["jobs"]))
        results_path = run_dir / manifest["files"]["results"]
        completed_job_ids = {
            record.get("job_id")
            for record in read_jsonl(results_path)
            if record.get("job_id")
        }
        if backend_id is not None and backend_id not in manifest["backends"]:
            raise ValueError(f"Unknown backend_id {backend_id!r}; expected one of: {', '.join(manifest['backends'])}")

        selected_jobs = [
            job for job in jobs
            if backend_id is None or job["backend_id"] == backend_id
        ]
        pending_jobs = [job for job in selected_jobs if job["job_id"] not in completed_job_ids]

        print(f"Run directory: {run_dir}")
        if backend_id is not None:
            print(f"Backend filter: {backend_id}")
        print(
            f"Jobs: {len(jobs)} total, {len(selected_jobs)} selected, "
            f"{len(completed_job_ids)} recorded, {len(pending_jobs)} pending"
        )
        if not pending_jobs:
            print("Nothing to do.")
            return

        dry_run = bool(self.config.get("api.dry_run"))
        max_workers = max(1, int(self.config.get("api.max_workers", 5) or 1))
        max_workers = min(max_workers, len(pending_jobs))
        max_consecutive_errors = max(1, int(self.config.get("api.max_consecutive_errors", 5) or 5))
        print(f"Generating with {max_workers} worker(s)")
        print(f"Stopping after {max_consecutive_errors} consecutive execution error(s)")
        if dry_run:
            print("DRY RUN: building prompts and writing dry_run result records without calling a backend")

        valid_count = 0
        invalid_count = 0
        dry_run_count = 0
        error_count = 0
        consecutive_error_count = 0
        start_total = time.time()
        stop_error = None

        executor = ThreadPoolExecutor(max_workers=max_workers)
        futures = {}
        next_job_idx = 0

        def submit_next_job() -> bool:
            nonlocal next_job_idx
            if next_job_idx >= len(pending_jobs):
                return False
            job = pending_jobs[next_job_idx]
            next_job_idx += 1
            futures[executor.submit(self.execute_job, job, manifest, dry_run)] = job
            return True

        for _ in range(max_workers):
            submit_next_job()

        interrupted = False
        try:
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    job = futures.pop(future)
                    try:
                        record = future.result()
                    except Exception as exc:
                        record = self.build_error_record(job=job, manifest=manifest, error=exc)
                        consecutive_error_count += 1
                    else:
                        consecutive_error_count = 0

                    append_jsonl(results_path, record)

                    if record["status"] == "valid":
                        valid_count += 1
                        print(f"Saved valid {job['job_id']} ({job['country']})")
                    elif record["status"] == "invalid":
                        invalid_count += 1
                        print(f"Saved invalid {job['job_id']} ({job['country']})")
                    elif record["status"] == "dry_run":
                        dry_run_count += 1
                        print(f"Saved dry-run {job['job_id']} ({job['country']})")
                    else:
                        error_count += 1
                        print(f"Saved error {job['job_id']} ({job['country']}): {record.get('error_message')}")

                    if consecutive_error_count >= max_consecutive_errors:
                        stop_error = (
                            f"Stopped after {consecutive_error_count} consecutive execution errors. "
                            "Already written results are preserved; unresolved jobs can be resumed later."
                        )
                        print(stop_error)
                        for pending_future in futures:
                            pending_future.cancel()
                        break

                    while len(futures) < max_workers and submit_next_job():
                        pass

                if stop_error is not None:
                    break
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted. Cancelling pending jobs; already written results are preserved.")
            for future in futures:
                future.cancel()
        finally:
            executor.shutdown(wait=not interrupted, cancel_futures=True)

        duration = time.time() - start_total
        print(
            f"Run update: {valid_count} valid, {invalid_count} invalid, "
            f"{dry_run_count} dry-run, {error_count} errors in {duration:.1f}s. Results: {results_path}"
        )
        if stop_error is not None:
            raise RuntimeError(stop_error)

    def execute_job(self, job: Dict[str, Any], manifest: Dict[str, Any], dry_run: bool) -> Dict[str, Any]:
        field_name = f"ISCED-F {job['isced_code']}"
        user_prompt = build_user_prompt(
            job["source_snippet"],
            job["grade_row"],
            job["country"],
            field_name,
            job["isced_code"],
            job["verb"],
        )
        messages: List[ChatCompletionMessageParam] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        base_record = self.base_result_record(job, manifest)
        if dry_run:
            if job["sample_index"] < 3:
                print(f"--- Dry-run prompt for {job['job_id']} ---")
                print(json.dumps(messages, indent=2, ensure_ascii=False))
            return {
                **base_record,
                "status": "dry_run",
                "dry_run": True,
                "persona_parsed": None,
                "response_raw": None,
                "response_text": None,
                "parse_error": None,
                "validation_errors": [],
            }

        backend = build_backend(job["backend_id"], manifest["backends"][job["backend_id"]])
        response = backend.generate(messages)
        assistant_text = response.get("response_text")
        persona_parsed = None
        parse_error = None
        validation_errors = []

        try:
            persona_parsed = parse_markdown_json(assistant_text) if assistant_text else None
            validation_errors = validate_persona(
                persona_parsed,
                expected_country=job["country"],
                expected_isced_code=job["isced_code"],
                expected_grades=job["grade_row"],
            )
        except Exception as exc:
            parse_error = f"{type(exc).__name__}: {exc}"

        return {
            **base_record,
            "status": "valid" if persona_parsed is not None and not validation_errors and parse_error is None else "invalid",
            "response_model": response.get("response_model"),
            "response_raw": response.get("response_raw"),
            "response_text": assistant_text,
            "latency_seconds": response.get("latency_seconds"),
            "persona_parsed": persona_parsed,
            "parse_error": parse_error,
            "validation_errors": validation_errors,
        }

    def base_result_record(self, job: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
        backend_config = manifest["backends"][job["backend_id"]]
        return {
            "id": uuid.uuid4().hex,
            "run_id": manifest["run_id"],
            "job_id": job["job_id"],
            "sample_index": job["sample_index"],
            "timestamp": self.utc_now(),
            "pipeline_version": manifest.get("pipeline_version"),
            "prompt_version": manifest.get("prompt_version"),
            "backend_id": job["backend_id"],
            "backend_type": backend_config.get("type"),
            "model": job["model"],
            "temperature": backend_config.get("temperature"),
            "country": job["country"],
            "isced_code": job["isced_code"],
            "verb": job["verb"],
            "grades_row": job["grade_row"],
        }

    def build_error_record(self, *, job: Dict[str, Any], manifest: Dict[str, Any], error: Exception) -> dict:
        return {
            **self.base_result_record(job, manifest),
            "status": "error",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "persona_parsed": None,
            "response_raw": None,
            "response_text": None,
            "parse_error": None,
            "validation_errors": [],
        }

    def prepare_samples(self) -> List[Dict[str, Any]]:
        per_country = self.config.get("generation.per_country")
        num_samples = self.config.get("generation.num_samples")

        if per_country is not None:
            total_samples = len(self.countries) * int(per_country)
            print(f"Preparing {per_country} jobs for each of {len(self.countries)} countries = {total_samples} total")
            return [
                {"country": country, "sample_num": i}
                for country in self.countries
                for i in range(int(per_country))
            ]

        if num_samples is None:
            raise ValueError("Set generation.num_samples or generation.per_country")

        return [{"country": None, "sample_num": i} for i in range(int(num_samples))]

    def validate_prepare_inputs(self) -> None:
        fixed_isced_code = self.config.get("generation.isced_code")

        expected_codes = (
            [normalize_isced_code(fixed_isced_code)]
            if fixed_isced_code is not None
            else [normalize_isced_code(code) for code in self.isced_sampler.isced_codes]
        )
        missing_snippet_codes = [
            code for code in expected_codes
            if code not in self.snippet_sampler.snippets
        ]
        if missing_snippet_codes:
            raise ValueError(
                "No snippets available for ISCED code(s): "
                + ", ".join(missing_snippet_codes)
            )

    def effective_random_seed(self) -> int:
        configured_seed = self.config.get("generation.random_seed")
        if configured_seed is None:
            return random.SystemRandom().randrange(0, 2**32)

        seed = int(configured_seed)
        if seed < 0 or seed >= 2**32:
            raise ValueError("generation.random_seed must be an integer from 0 to 4294967295")
        return seed

    def generate_grades(self, num_samples: int, seed: Optional[int] = None) -> List[List[int]]:
        _, pmf = load_grade_pmf(self.base_path / self.config.get("paths.grade_pmf_csv"))
        return generate_correlated_grades(
            N=num_samples,
            pmf=pmf,
            min_grades=self.config.get("generation.min_grades"),
            max_grades=self.config.get("generation.max_grades"),
            rho=self.config.get("generation.grade_rho"),
            seed=seed,
        )

    def backend_configs(self) -> Dict[str, Dict[str, Any]]:
        configured = self.config.get("backends")
        if configured:
            return configured

        return {
            "remote": {
                "type": "openai",
                "model": self.config.get("api.model"),
                "temperature": self.config.get("api.temperature"),
                "api_key_env": "OPENAI_API_KEY",
            }
        }

    def assign_backends(self, total_jobs: int) -> List[str]:
        backend_configs = self.backend_configs()
        backend_ids = list(backend_configs.keys())
        split_config = self.config.get("generation.backend_split")

        if not backend_ids:
            raise ValueError("At least one backend must be configured")
        if total_jobs == 0:
            return []
        if not split_config:
            return [backend_ids[0]] * total_jobs

        unknown_backends = sorted(set(split_config.keys()) - set(backend_ids))
        if unknown_backends:
            raise ValueError(f"Backend split references unknown backend(s): {', '.join(unknown_backends)}")

        counts = {backend_id: 0 for backend_id in backend_ids}
        ratio_entries = []
        unspecified = []

        for backend_id in backend_ids:
            value = split_config.get(backend_id)
            if isinstance(value, dict) and value.get("count") is not None:
                counts[backend_id] = int(value["count"])
            elif isinstance(value, dict) and value.get("ratio") is not None:
                ratio_entries.append((backend_id, float(value["ratio"])))
            elif isinstance(value, int):
                counts[backend_id] = value
            elif isinstance(value, float):
                ratio_entries.append((backend_id, value))
            else:
                unspecified.append(backend_id)

        assigned = sum(counts.values())
        if assigned > total_jobs:
            raise ValueError(f"Backend split assigns {assigned} jobs, more than total {total_jobs}")

        remaining = total_jobs - assigned
        if ratio_entries:
            ratio_total = sum(ratio for _, ratio in ratio_entries)
            if ratio_total <= 0:
                raise ValueError("Backend split ratios must sum to more than zero")
            ratio_counts = []
            used = 0
            for backend_id, ratio in ratio_entries:
                exact = remaining * ratio / ratio_total
                count = int(exact)
                ratio_counts.append((backend_id, count, exact - count))
                used += count
            leftovers = remaining - used
            ratio_counts.sort(key=lambda item: item[2], reverse=True)
            for idx in range(leftovers):
                backend_id, count, frac = ratio_counts[idx % len(ratio_counts)]
                ratio_counts[idx % len(ratio_counts)] = (backend_id, count + 1, frac)
            for backend_id, count, _ in ratio_counts:
                counts[backend_id] += count
        elif unspecified:
            for idx in range(remaining):
                counts[unspecified[idx % len(unspecified)]] += 1
        elif remaining:
            counts[backend_ids[-1]] += remaining

        assignments = []
        for backend_id in backend_ids:
            assignments.extend([backend_id] * counts[backend_id])
        if len(assignments) != total_jobs:
            raise ValueError(f"Backend split produced {len(assignments)} assignments for {total_jobs} jobs")
        random.shuffle(assignments)
        return assignments

    def output_root(self) -> Path:
        return self.base_path / self.config.get("paths.output_dir") / self.config.get("output.folder")

    def latest_run_dir(self) -> Path:
        root = self.output_root()
        candidates = [
            path for path in root.iterdir()
            if path.is_dir() and (path / "manifest.json").exists()
        ] if root.exists() else []
        if not candidates:
            raise FileNotFoundError(f"No prepared run directories found under {root}")
        return max(candidates, key=lambda path: path.stat().st_mtime)
