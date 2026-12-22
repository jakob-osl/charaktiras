"""
Gaussian Copula module for generating correlated discrete variables.

This module provides utilities to generate discrete variables (e.g., grades)
with a specified probability distribution and correlation structure using
the Gaussian Copula method.

Usage:
    _, pmf = load_grade_pmf(Path("data/grade_pmf.csv"))
    grades = generate_correlated_grades(
        N=1000,
        pmf=pmf,
        min_grades=5,
        max_grades=10,
        rho=0.6
    )
"""

import csv
from pathlib import Path
from typing import List, Optional

import numpy as np
from scipy.stats import norm, multivariate_normal, spearmanr
from itertools import combinations

DEFAULT_RHO = 0.6


def load_grade_pmf(path: Path) -> tuple[List[int], np.ndarray]:
    """
    Load grade probabilities from a CSV with columns: grade, probability.

    Grades are sorted numerically before probabilities are returned, so the
    resulting PMF can be used by `generate_correlated_grades`.
    """
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not {"grade", "probability"}.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain grade and probability columns")
        for line_no, row in enumerate(reader, start=2):
            try:
                grade = int(row["grade"])
                probability = float(row["probability"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid grade PMF row {line_no} in {path}") from exc
            if grade <= 0:
                raise ValueError(f"Grade must be positive in row {line_no} of {path}")
            if probability < 0:
                raise ValueError(f"Probability must be non-negative in row {line_no} of {path}")
            rows.append((grade, probability))

    if not rows:
        raise ValueError(f"No grade probabilities found in {path}")

    rows.sort(key=lambda item: item[0])
    grades = [grade for grade, _ in rows]
    if len(grades) != len(set(grades)):
        raise ValueError(f"Duplicate grade values found in {path}")
    if grades != list(range(1, len(grades) + 1)):
        raise ValueError(f"Grades in {path} must be consecutive integers starting at 1")

    pmf = np.array([probability for _, probability in rows], dtype=float)
    if not np.isclose(pmf.sum(), 1.0):
        raise ValueError(f"Grade probabilities in {path} must sum to 1")

    return grades, pmf


def build_correlation_matrix(num_vars: int, rho: float) -> np.ndarray:
    """
    Build a correlation matrix with rho off-diagonal elements.
    
    Parameters
    ----------
    num_vars : int
        Number of variables
    rho : float
        Correlation coefficient (between 0 and 1)
        
    Returns
    -------
    np.ndarray
        Correlation matrix with 1s on diagonal and rho off-diagonal
    """
    Sigma = np.full((num_vars, num_vars), rho)
    np.fill_diagonal(Sigma, 1.0)
    return Sigma


def generate_correlated_grades(
    N: int,
    pmf: np.ndarray,
    min_grades: int = 5,
    max_grades: int = 10,
    rho: float = DEFAULT_RHO,
    seed: Optional[int] = None,
) -> List[List[int]]:
    """
    Generate correlated grades using a Gaussian copula.

    Each sample (student) receives a random number of grades between
    `min_grades` and `max_grades`. Grades follow the discrete distribution
    defined by `pmf` and are correlated via a constant-correlation model.

    Returns
    -------
    List[List[int]]
        One list per student containing integer grades.
    """

    if not np.isclose(pmf.sum(), 1.0):
        raise ValueError("PMF must sum to 1")

    if min_grades > max_grades:
        raise ValueError("min_grades must be <= max_grades")

    rng = np.random.default_rng(seed)

    # Precompute grade CDF once
    cdf = np.cumsum(pmf)

    # Draw number of grades for each student
    num_grades_samples = rng.integers(min_grades, max_grades + 1, size=N)


    # Process each group of equal dimension together
    grades: List[Optional[List[int]]] = [None] * N

    for d in range(min_grades, max_grades + 1):

        idx = np.where(num_grades_samples == d)[0]
        if len(idx) == 0:
            continue

        Sigma = build_correlation_matrix(d, rho)
        mean = np.zeros(d)

        Z = multivariate_normal(mean=mean, cov=Sigma).rvs(size=len(idx))  # type: ignore
        Z = np.atleast_2d(Z)

        U = norm.cdf(Z)
        student_grades = np.searchsorted(cdf, U) + 1

        for i, student_idx in enumerate(idx):
            grades[student_idx] = student_grades[i].tolist()

    return grades  # type: ignore


def compute_statistics(grades, pmf):
    """
    Compute statistics for generated grades.
    
    Parameters
    ----------
    grades : list of lists
        Generated grades, where each sublist is for one sample
    pmf : np.ndarray
        Target probability mass function ordered by grade value 1..K.
        
    Returns
    -------
    dict
        Dictionary containing:
        - 'empirical_pmf': empirical distribution
        - 'target_pmf': target distribution
        - 'estimated_spearman_correlation': Scalar estimate of pairwise Spearman correlation
    """
    all_grades_flat = [grade for student in grades for grade in student]
    num_grades_total = len(all_grades_flat)
    empirical_pmf = np.bincount(all_grades_flat, minlength=len(pmf) + 1)[1:] / num_grades_total
    
    # Collect all pairwise grades for correlation estimation
    listA = []
    listB = []
    for student in grades:
        if len(student) >= 2:
            for g1, g2 in combinations(student, 2):
                listA.append(g1)
                listB.append(g2)
    
    if listA:
        spearman_corr, _ = spearmanr(listA, listB)
    else:
        spearman_corr = None
    
    return {
        'empirical_pmf': empirical_pmf,
        'target_pmf': pmf,
        'estimated_spearman_correlation': spearman_corr
    }

