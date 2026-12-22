# Sample an ISCED field of study using the distribution for a given country.

import pandas as pd
import numpy as np
import random
from pathlib import Path
from typing import Iterable, List


class ISCEDSampler:
    def __init__(self, distribution_csv_path: Path):
        self.df = pd.read_csv(distribution_csv_path)
        
        # Normalize column names (important)
        self.isced_codes = [col for col in self.df.columns if col != "country"]
        
        # Build lookup: country -> probability vector
        self.country_probs = {}
        
        for _, row in self.df.iterrows():
            country = row["country"]
            values = np.array([row[c] for c in self.isced_codes], dtype=float)
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
            values = np.clip(values, 0.0, None)
            
            # Normalize valid rows, should not not happen for this dataset
            # Just keep this in mind maybe?
            total = values.sum()
            if total > 0:
                self.country_probs[country] = values / total

    def countries_without_distribution(self, countries: Iterable[str]) -> List[str]:
        return [country for country in countries if country not in self.country_probs]

    def sample_isced(self, country: str) -> str:
        if country not in self.country_probs:
            return random.choice(self.isced_codes)
        
        probs = self.country_probs[country]
        return np.random.choice(self.isced_codes, p=probs)
