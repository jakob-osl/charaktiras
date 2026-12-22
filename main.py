#!/usr/bin/env python3
"""
Main entry point for the Charaktiras persona generation pipeline.
"""

import argparse
from pathlib import Path
from charaktiras.config import load_config
from charaktiras.pipeline import PersonaGenerationPipeline

from dotenv import load_dotenv
load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Charaktiras: Modular Persona Generation Pipeline")
    parser.add_argument(
        "command",
        nargs="?",
        choices=["prepare", "run", "resume", "failed-jobs", "extract-failed-jobs"],
        default="run",
        help="prepare writes jobs only; run prepares a new run and executes it; resume executes an existing run; failed-jobs copies only failed job records into a new run folder",
    )
    parser.add_argument("--config", help="Path to config file", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Don't call the API; just show prepared messages")
    parser.add_argument("--model", help="OpenAI model to use")
    parser.add_argument("--temperature", type=float, help="Sampling temperature to pass to the OpenAI API")
    parser.add_argument("--max-workers", type=int, help="Number of concurrent LLM requests")
    parser.add_argument("--output-folder", help="Output folder name")
    parser.add_argument("--run-dir", help="Prepared run directory to resume/run or to filter failed jobs from")
    parser.add_argument("--output-dir", help="Destination directory when extracting failed jobs into a new run folder")
    parser.add_argument("--backend-id", help="Only run jobs assigned to this backend id, e.g. remote or local")
    parser.add_argument("--failed-status", action="append", default=None, help="Result status considered failed when extracting failed jobs; repeatable, defaults to invalid,error")
    parser.add_argument("-n", type=int, help="Number of samples")
    parser.add_argument("--per-country", type=int, help="Number of personas per country")
    parser.add_argument("--isced-code", type=str, help="ISCED field code to use for text sampling from CSV")
    parser.add_argument("--isced-csv", type=str, help="Path to ISCED classified snippets CSV")
    
    args = parser.parse_args()
    
    # Load configuration
    config_path = Path(args.config)
    if not config_path.exists():
        config_path = Path(__file__).parent / args.config
    
    config = load_config(config_path)
    
    # Override config with CLI args
    if args.dry_run:
        config._config['api']['dry_run'] = True
    if args.model:
        config._config['api']['model'] = args.model
        if config._config.get('backends', {}).get('remote'):
            config._config['backends']['remote']['model'] = args.model
    if args.temperature is not None:
        config._config['api']['temperature'] = args.temperature
        if config._config.get('backends', {}).get('remote'):
            config._config['backends']['remote']['temperature'] = args.temperature
    if args.max_workers:
        config._config['api']['max_workers'] = args.max_workers
    if args.output_folder:
        config._config['output']['folder'] = args.output_folder
    if args.n is not None:
        config._config['generation']['num_samples'] = args.n
        config._config['generation']['per_country'] = None
    if args.per_country is not None:
        config._config['generation']['per_country'] = args.per_country
        config._config['generation']['num_samples'] = None
    if args.isced_code:
        config._config.setdefault('generation', {})['isced_code'] = args.isced_code
    if args.isced_csv:
        config._config.setdefault('paths', {})['isced_csv'] = args.isced_csv
    
    # Run the pipeline
    pipeline = PersonaGenerationPipeline(config)
    if args.command in {"failed-jobs", "extract-failed-jobs"}:
        if not args.run_dir:
            raise SystemExit("--run-dir is required when extracting failed jobs")
        from charaktiras.filter_failed_jobs import extract_failed_jobs
        output_dir = Path(args.output_dir) if args.output_dir else None
        target = extract_failed_jobs(Path(args.run_dir), output_dir=output_dir, statuses=args.failed_status)
        print(f"Wrote failed-job run to: {target}")
        return

    if args.command == "prepare":
        pipeline.prepare()
        return

    if args.run_dir:
        pipeline.run_existing(Path(args.run_dir), backend_id=args.backend_id)
        return

    if args.command == "resume":
        pipeline.run_existing(pipeline.latest_run_dir(), backend_id=args.backend_id)
        return

    pipeline.run(backend_id=args.backend_id)

if __name__ == "__main__":
    main()
