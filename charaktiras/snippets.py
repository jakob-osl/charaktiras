# Sample text passages by ISCED field, optionally weighting them by classification score.

import pandas as pd
import numpy as np
import random
from pathlib import Path
from typing import Optional, Dict, List


def normalize_isced_code(code) -> str:
    text = str(code).strip()
    if text.isdigit() and 1 <= int(text) <= 9:
        return f"{int(text):02d}"
    return text


class SnippetSampler:
    def __init__(
        self,
        csv_path: Path,
        use_scores: bool = True,
        min_score: Optional[float] = None,
        fallback_to_wikitext: bool = False,
    ):
        self.csv_path = csv_path
        self.use_scores = use_scores
        self.min_score = min_score
        self.fallback_to_wikitext = fallback_to_wikitext

        if not csv_path.exists():
            raise FileNotFoundError(f"Snippet CSV not found: {csv_path}")

        df = pd.read_csv(csv_path, dtype={"isced_code": str})

        # Basic validation
        required_cols = {"snippet", "isced_code"}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"CSV must contain columns {required_cols}")
        df["isced_code"] = df["isced_code"].map(normalize_isced_code)

        # Optional filtering
        if min_score is not None and "score" in df.columns:
            df = df[df["score"] >= min_score]

        # Build lookup: isced_code -> snippets (+ optional weights)
        self.snippets: Dict[str, List[str]] = {}
        self.weights: Dict[str, Optional[np.ndarray]] = {}

        for code, group in df.groupby("isced_code"):
            snippets = group["snippet"].astype(str).str.strip().tolist()
            snippets = [s for s in snippets if s]

            if not snippets:
                continue

            self.snippets[normalize_isced_code(code)] = snippets

            if self.use_scores and "score" in group.columns:
                scores = group["score"].fillna(0).to_numpy(dtype=float)

                # Avoid zero-probability issues
                scores = np.clip(scores, 1e-6, None)
                probs = scores / scores.sum()
                self.weights[normalize_isced_code(code)] = probs
            else:
                self.weights[normalize_isced_code(code)] = None

        # Cache all snippets for diagnostics.
        self.all_snippets = [
            s for lst in self.snippets.values() for s in lst
        ]

    def sample(self, isced_code: Optional[str] = None) -> str:
        """
        Sample a snippet.
        """
        normalized_code = normalize_isced_code(isced_code) if isced_code else None
        if normalized_code and normalized_code in self.snippets:
            snippets = self.snippets[normalized_code]
            weights = self.weights.get(normalized_code)

            if weights is not None:
                return np.random.choice(snippets, p=weights)
            return random.choice(snippets)

        if normalized_code:
            raise ValueError(f"No snippets available for isced_code={normalized_code}")

        if self.fallback_to_wikitext:
            return self._sample_wikitext()

        raise ValueError("isced_code is required for snippet sampling")

    def _sample_wikitext(self) -> str:
        from charaktiras.loader import load_wikitext_dataset

        ds = load_wikitext_dataset()

        while True:
            row = ds[random.randint(0, len(ds) - 1)]
            text = row["text"]
            if len(text) >= 100:
                return text
