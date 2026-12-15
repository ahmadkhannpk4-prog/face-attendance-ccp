"""
recognition.py — reusable face recognition primitives.

DESIGN CONTRACT (defend each of these in the viva):

  Embeddings are L2-normalised before use. Reason: ArcFace-family models
  (including w600k_mbf inside buffalo_s) are trained with angular-margin loss.
  The natural distance is cosine, which ignores magnitude. Normalising first
  lets every downstream function use dot product as cosine.

  Template = outlier-rejected mean of normalised enrolment embeddings.
  One template per identity keeps the database small and matching is one
  dot product per enrolled identity. The single outlier drop protects against
  a bad enrolment photo (blur / bystander / closed eyes) without any change
  to the matching rule.

  Three-zone decision logic (accept / review / reject). The assignment
  requires BOTH unknown rejection AND graceful degradation. A single threshold
  cannot do both; three zones map directly to those two requirements.

  All thresholds come from measured data. This module never chooses a
  threshold; it only consumes thresholds that calibration has produced.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Optional
import numpy as np


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return v / ||v|| along the last axis. Safe for zero vectors."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two 1-D vectors."""
    a = l2_normalize(np.asarray(a, dtype=np.float64))
    b = l2_normalize(np.asarray(b, dtype=np.float64))
    return float(a @ b)


@dataclass
class EnrolmentStats:
    n_input: int
    n_used: int
    within_mean_sim: float
    within_min_sim: float
    dropped: int


def build_template(
    embeddings: Iterable[np.ndarray],
    outlier_std_factor: float = 1.0,
) -> tuple[np.ndarray, EnrolmentStats]:
    """
    Build one 512-D template from N enrolment embeddings.

    1. L2-normalise every embedding.
    2. Compute pairwise cosine matrix; each image's "typical similarity" is
       its mean similarity to the others.
    3. If N >= 5, drop AT MOST one image whose typical similarity is more
       than outlier_std_factor standard deviations below the group median.
       Never drop below 3 kept images.
    4. Template = L2-normalised mean of kept embeddings.
    """
    E = np.stack([l2_normalize(np.asarray(e, dtype=np.float64)) for e in embeddings], axis=0)
    n_in = E.shape[0]
    if n_in < 1:
        raise ValueError("At least one enrolment embedding required")

    S = E @ E.T
    np.fill_diagonal(S, np.nan)
    per_image_sim = np.nanmean(S, axis=1)

    dropped = 0
    if n_in >= 5:
        med = float(np.nanmedian(per_image_sim))
        std = float(np.nanstd(per_image_sim))
        threshold = med - outlier_std_factor * std
        worst = int(np.nanargmin(per_image_sim))
        if per_image_sim[worst] < threshold and n_in - 1 >= 3:
            E = np.delete(E, worst, axis=0)
            dropped = 1

    template = l2_normalize(E.mean(axis=0))

    S2 = E @ E.T
    np.fill_diagonal(S2, np.nan)
    within_mean = float(np.nanmean(S2))
    within_min = float(np.nanmin(S2))

    return template, EnrolmentStats(
        n_input=n_in, n_used=int(E.shape[0]),
        within_mean_sim=within_mean, within_min_sim=within_min,
        dropped=dropped,
    )


@dataclass
class MatchResult:
    identity: Optional[str]
    similarity: float
    decision: str  # "accept" | "review" | "reject"


def match(
    query_embedding: np.ndarray,
    templates: dict[str, np.ndarray],
    t_accept: float,
    t_reject: float,
) -> MatchResult:
    """
    Compare the query against every enrolled template.

    Open-set semantics:
      * best sim >= t_accept          -> ACCEPT best identity
      * t_reject <= best sim < accept -> REVIEW best identity (teacher confirms)
      * best sim < t_reject           -> REJECT (identity=None)
    """
    q = l2_normalize(np.asarray(query_embedding, dtype=np.float64))
    best_id: Optional[str] = None
    best_sim: float = -1.0
    for ident, t in templates.items():
        s = float(q @ l2_normalize(t))
        if s > best_sim:
            best_sim, best_id = s, ident

    if best_sim >= t_accept:
        decision = "accept"
    elif best_sim >= t_reject:
        decision = "review"
    else:
        decision = "reject"
        best_id = None
    return MatchResult(identity=best_id, similarity=best_sim, decision=decision)
