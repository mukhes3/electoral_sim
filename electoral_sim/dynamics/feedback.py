"""Projected voter and platform updates for the electoral dynamics model."""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.distance import cdist

from electoral_sim.candidates import CandidateSet
from electoral_sim.electorate import Electorate
from electoral_sim.policy import PolicyOutcome


Bounds = tuple[ArrayLike, ArrayLike]
DistanceResponse = Callable[[np.ndarray], ArrayLike]
_Box = tuple[np.ndarray, np.ndarray]


def _matrix(value: ArrayLike, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.ndim != 2 or min(result.shape) == 0 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite 2D array.")
    return result


def _voter_positions(electorate: Electorate | ArrayLike) -> np.ndarray:
    values = electorate.preferences if isinstance(electorate, Electorate) else electorate
    return _matrix(values, "Voter positions")


def _candidate_positions(candidates: CandidateSet | ArrayLike) -> np.ndarray:
    values = candidates.positions if isinstance(candidates, CandidateSet) else candidates
    return _matrix(values, "Candidate positions")


def _vector(value: ArrayLike, dimensions: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (dimensions,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector of length {dimensions}.")
    return result


def _policy_vector(policy: PolicyOutcome | ArrayLike, dimensions: int) -> np.ndarray:
    values = policy.vector if isinstance(policy, PolicyOutcome) else policy
    return _vector(values, dimensions, "Policy")


def _finite_scalar(value: float, name: str) -> float:
    scalar = np.asarray(value, dtype=float)
    if scalar.ndim != 0 or not np.isfinite(scalar):
        raise ValueError(f"{name} must be a finite scalar.")
    return float(scalar)


def _box(bounds: Bounds, dimensions: int, *, unit_cube: bool = False) -> _Box:
    try:
        lower, upper = (np.asarray(value, dtype=float) for value in bounds)
    except (TypeError, ValueError) as error:
        raise ValueError("Bounds must contain lower and upper box limits.") from error
    for endpoint in (lower, upper):
        if endpoint.shape not in ((), (dimensions,)) or not np.isfinite(endpoint).all():
            raise ValueError("Box limits must be finite scalars or one value per dimension.")
    if np.any(lower > upper):
        raise ValueError("Every lower box limit must be at most the upper limit.")
    if unit_cube and (np.any(lower < 0) or np.any(upper > 1)):
        raise ValueError("Bounds for Electorate and CandidateSet inputs must be within [0, 1].")
    return lower, upper


def _check_membership(points: np.ndarray, box: _Box, name: str) -> None:
    lower, upper = box
    if np.any(points < lower) or np.any(points > upper):
        raise ValueError(f"{name} must lie inside the projection box.")


def _shock_array(shocks: ArrayLike | None, shape: tuple[int, int]) -> np.ndarray | None:
    if shocks is None:
        return None
    result = np.asarray(shocks, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError("Shocks must be a finite array matching the updated positions.")
    return result


def _rates(response: DistanceResponse, distances: np.ndarray) -> np.ndarray:
    if not callable(response):
        raise ValueError("Response must be a callable taking a vector of distances.")
    if not np.isfinite(distances).all():
        raise ValueError("Response distances must be finite.")
    rates = np.asarray(response(distances), dtype=float)
    if rates.shape not in ((), distances.shape) or not np.isfinite(rates).all():
        raise ValueError("Response must return a finite scalar or one rate per distance.")
    return np.broadcast_to(rates, distances.shape)


def _project(points: np.ndarray, shocks: np.ndarray | None, box: _Box) -> np.ndarray:
    if shocks is not None:
        points = points + shocks
    if not np.isfinite(points).all():
        raise ValueError("Updated positions must be finite before projection.")
    return np.clip(points, *box)


def _voter_inputs(
    electorate: Electorate | ArrayLike,
    anchor_strength: float,
    anchor: ArrayLike | None,
    bounds: Bounds,
) -> tuple[np.ndarray, np.ndarray, _Box]:
    voters = _voter_positions(electorate)
    box = _box(bounds, voters.shape[1], unit_cube=isinstance(electorate, Electorate))
    _check_membership(voters, box, "Voter positions")
    strength = _finite_scalar(anchor_strength, "Anchor strength")
    if anchor is None:
        common_anchor = voters.mean(axis=0)
        if not np.isfinite(common_anchor).all():
            raise ValueError("The electorate mean must be finite.")
        common_anchor = np.clip(common_anchor, *box)
    else:
        common_anchor = _vector(anchor, voters.shape[1], "Anchor")
    _check_membership(common_anchor, box, "Anchor")
    return voters, strength * (common_anchor - voters), box


def _advance_voters(
    voters: np.ndarray,
    policy: np.ndarray,
    response: DistanceResponse,
    anchor_move: np.ndarray,
    shocks: np.ndarray | None,
    box: _Box,
) -> tuple[np.ndarray, float]:
    toward_policy = policy - voters
    distances = np.hypot.reduce(toward_policy, axis=1)
    radius = float(distances.max())
    rates = _rates(response, distances)
    moved = voters + anchor_move + rates[:, None] * toward_policy
    return _project(moved, shocks, box), radius


def voter_step(
    electorate: Electorate | ArrayLike,
    policy: PolicyOutcome | ArrayLike,
    response: DistanceResponse,
    *,
    anchor_strength: float = 0.0,
    anchor: ArrayLike | None = None,
    shocks: ArrayLike | None = None,
    bounds: Bounds = (0.0, 1.0),
) -> Electorate | np.ndarray:
    """Update voters toward a common anchor and the implemented policy.

    The vectorized response gives the signed rate toward the policy at each
    distance. A zero anchor strength gives the winner-only update. The
    default anchor is the current electorate mean. Position-shaped shocks
    are added before Euclidean projection onto the box.

    Pass an Electorate to retain its type and group metadata. Array inputs
    have shape (voters, dimensions) and use the supplied box limits.
    """
    voters, anchor_move, box = _voter_inputs(electorate, anchor_strength, anchor, bounds)
    policy_position = _policy_vector(policy, voters.shape[1])
    _check_membership(policy_position, box, "Policy")
    innovations = _shock_array(shocks, voters.shape)
    moved, _ = _advance_voters(voters, policy_position, response, anchor_move, innovations, box)
    if isinstance(electorate, Electorate):
        return Electorate(
            moved,
            dim_names=list(electorate.dim_names) if electorate.dim_names is not None else None,
            group_ids=electorate.group_ids.copy() if electorate.group_ids is not None else None,
            group_names=electorate.group_names,
        )
    return moved


def _support_distances(
    electorate: Electorate | ArrayLike,
    candidates: CandidateSet | ArrayLike,
) -> np.ndarray:
    voters = _voter_positions(electorate)
    platforms = _candidate_positions(candidates)
    if voters.shape[1] != platforms.shape[1]:
        raise ValueError("Voter and candidate dimensions must match.")
    squared = cdist(voters, platforms, metric="sqeuclidean")
    if not np.isfinite(squared).all():
        raise ValueError("Squared voter-to-candidate distances must be finite.")
    return squared


def gaussian_support_weights(
    electorate: Electorate | ArrayLike,
    candidates: CandidateSet | ArrayLike,
    bandwidth: float,
) -> np.ndarray:
    """Return row-normalized Gaussian support, exp(-distance**2 / bandwidth**2).

    Very small relative weights may round to zero at extreme bandwidths.
    """
    scale = _finite_scalar(bandwidth, "Bandwidth")
    if scale <= 0:
        raise ValueError("Bandwidth must be positive.")
    squared = _support_distances(electorate, candidates)
    shifted = squared - squared.min(axis=1, keepdims=True)
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(-(shifted / scale) / scale)
    return weights / weights.sum(axis=1, keepdims=True)


def nearest_support_weights(
    electorate: Electorate | ArrayLike,
    candidates: CandidateSet | ArrayLike,
) -> np.ndarray:
    """Assign each voter to the nearest candidate, breaking ties by index."""
    squared = _support_distances(electorate, candidates)
    assigned = squared.argmin(axis=1)
    weights = np.zeros_like(squared)
    weights[np.arange(len(assigned)), assigned] = 1.0
    return weights


def supporter_centroids(
    electorate: Electorate | ArrayLike,
    support_weights: ArrayLike,
) -> np.ndarray:
    """Compute one support-weighted voter mean per candidate.

    Each row assigns a voter's nonnegative weights across candidates.
    Row sums must be within 1e-6 of one to accommodate roundoff, and are
    renormalized in double precision. A zero-support candidate uses the
    full electorate mean.
    """
    voters = _voter_positions(electorate)
    weights = _matrix(support_weights, "Support weights")
    if weights.shape[0] != len(voters):
        raise ValueError("Support weights must have one row per voter.")
    row_sums = weights.sum(axis=1, keepdims=True)
    if np.any(weights < 0) or not np.allclose(row_sums, 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("Support weights must be nonnegative with each row summing to one.")

    weights = weights / row_sums
    mass = weights.sum(axis=0)
    conditional = np.divide(weights, mass, out=np.zeros_like(weights), where=mass > 0)
    targets = conditional.T @ voters
    targets[mass == 0] = voters.mean(axis=0)
    return targets


def _advance_candidates(
    voters: np.ndarray,
    platforms: np.ndarray,
    targets: np.ndarray,
    response: DistanceResponse,
    mean_reversion: float,
    shocks: np.ndarray | None,
    box: _Box,
) -> np.ndarray:
    strength = _finite_scalar(mean_reversion, "Mean reversion")
    if strength < 0:
        raise ValueError("Mean reversion must be nonnegative.")
    toward_support = targets - platforms
    gaps = np.hypot.reduce(toward_support, axis=1)
    rates = _rates(response, gaps)
    moved = platforms + rates[:, None] * toward_support + strength * (voters.mean(axis=0) - platforms)
    return _project(moved, shocks, box)


def candidate_step(
    electorate: Electorate | ArrayLike,
    candidates: CandidateSet | ArrayLike,
    response: DistanceResponse,
    *,
    support_weights: ArrayLike,
    mean_reversion: float = 0.0,
    shocks: ArrayLike | None = None,
    bounds: Bounds = (0.0, 1.0),
) -> CandidateSet | np.ndarray:
    """Move platforms toward supporter centroids and the electorate mean.

    Pass the electorate and platforms at the beginning of the round.
    Response rates depend on the current platform-to-supporter distance.
    Shocks are added before box projection. A CandidateSet input retains
    its type and labels in the returned slate.
    """
    voters = _voter_positions(electorate)
    platforms = _candidate_positions(candidates)
    if voters.shape[1] != platforms.shape[1]:
        raise ValueError("Voter and candidate dimensions must match.")
    typed = isinstance(electorate, Electorate) or isinstance(candidates, CandidateSet)
    box = _box(bounds, voters.shape[1], unit_cube=typed)
    _check_membership(voters, box, "Voter positions")
    _check_membership(platforms, box, "Candidate positions")
    innovations = _shock_array(shocks, platforms.shape)
    targets = supporter_centroids(voters, support_weights)
    if len(targets) != len(platforms):
        raise ValueError("Support weights must have one column per candidate.")
    moved = _advance_candidates(voters, platforms, targets, response, mean_reversion, innovations, box)
    if isinstance(candidates, CandidateSet):
        return CandidateSet(moved, list(candidates.labels))
    return moved


__all__ = [
    "candidate_step",
    "gaussian_support_weights",
    "nearest_support_weights",
    "supporter_centroids",
    "voter_step",
]
