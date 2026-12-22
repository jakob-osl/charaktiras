# Load country lists and sample passages from WikiText or a field-specific snippet CSV.

from pathlib import Path
import random
from datasets import load_dataset
import os
import csv
from typing import List, Optional

# Helps to cache and avoid redownloading
# However, doesn't work all the time without hugging face token (adapt if higher rates are neeeded)
os.environ['HF_DATASETS_OFFLINE'] = '1'

_dataset = None


def load_countries(countries_path: Path) -> List[str]:
    """Load all countries from file."""
    if not countries_path.exists():
        raise FileNotFoundError(f"Countries file not found: {countries_path}")
    return [line.strip() for line in countries_path.read_text().strip().split('\n') if line.strip()]


def get_random_country(countries: List[str]) -> str:
    """Get a random country from the list."""
    return random.choice(countries)


def load_wikitext_dataset():
    """Load the wikitext dataset."""
    global _dataset
    if _dataset is None:
        _dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
    return _dataset


def get_random_text(isced_code: Optional[str] = None, csv_path: Optional[str] = None) -> str:
    """Get a random text snippet.

    If isced_code is provided, load from a CSV with columns [snippet, isced_code, score].
    Otherwise, sample from the wikitext dataset.
    """
    if csv_path is None:
        csv_path = str(Path(__file__).with_name("classification_wikitext_isced_embeddings_expanded.csv"))

    if isced_code:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        snippets = []
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("isced_code") == str(isced_code):
                    snippet_text = row.get("snippet", "").strip()
                    if snippet_text:
                        snippets.append(snippet_text)

        if not snippets:
            raise ValueError(f"No snippets found in {path} for isced_code={isced_code}")

        return random.choice(snippets)

    ds = load_wikitext_dataset()
    index = random.randint(0, len(ds) - 1)
    row = ds[index]
    text = row["text"]
    
    if len(text) < 100:
        return get_random_text()
    return text
