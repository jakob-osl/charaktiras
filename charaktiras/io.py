# Read system prompts and store generation records in JSON and JSONL files.

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable


def load_system_prompt(path: Path) -> str:
    """
    Load the system prompt from file.
    """
    if not path.exists():
        raise FileNotFoundError(f"System prompt not found: {path}")
    return path.read_text()


def save_record(out_dir: Path, record: dict) -> Path:
    """
    Save a record to a JSON file in the output directory.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"record_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}.json"
    path = out_dir / name
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    return path


def make_run_jsonl_path(out_dir: Path, run_id: str | None = None) -> Path:
    """
    Build one JSONL output path for a full pipeline run.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_id or uuid.uuid4().hex[:8]
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return out_dir / f"run_{timestamp}_{run_id}.jsonl"


def append_jsonl(path: Path, record: dict) -> Path:
    """
    Append one JSON-serializable record as a JSONL line.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False))
        f.write("\n")
    return path


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    """
    Yield records from a JSONL file. Empty or missing files produce no records.
    """
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path} line {line_no}: {exc}") from exc


def write_json(path: Path, record: dict) -> Path:
    """
    Write one JSON object with stable formatting.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
