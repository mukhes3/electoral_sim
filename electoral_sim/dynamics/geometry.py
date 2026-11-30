"""Geometric summaries for the election feedback model in Euclidean policy space."""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike

from electoral_sim.candidates import CandidateSet
from electoral_sim.electorate import Electorate
from electoral_sim.policy import PolicyOutcome


@dataclass(frozen=True)
class GroupDispersionComponent:
    """A group's label, voter count, population share, centroid and variance."""

    group_id: Hashable
    size: int
    share: float
    centroid: tuple[float, ...]
    dispersion: float


@dataclass(frozen=True)
class GroupPairDispersion:
    """A pair's labels, Euclidean centroid distance and weighted square.

    The contribution to between-group dispersion is the squared centroid
    distance multiplied by the shares of both groups.
    """

    group_a: Hashable
    group_b: Hashable
    distance: float
    contribution: float


@dataclass(frozen=True)
class GroupDispersion:
    """Total, within-group and between-group voter variance with components.

    Within-group variance is the share-weighted average of group variances.
    Between-group variance is the sum of the unordered pair contributions.
    """

    total: float
    within: float
    between: float
    groups: tuple[GroupDispersionComponent, ...]
    pairs: tuple[GroupPairDispersion, ...]


def _point_array(points: ArrayLike | Electorate | CandidateSet, name: str) -> np.ndarray:
    if isinstance(points, Electorate):
        points = points.preferences
    elif isinstance(points, CandidateSet):
        points = points.positions
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or 0 in array.shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a nonempty, finite (count, dimensions) array.")
    return array


def _dispersion(points: np.ndarray) -> float:
    # Shifting before centering avoids unnecessary cancellation at large offsets.
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = points - points[0]
        centered = offsets - offsets.mean(axis=0)
        result = float(np.mean(np.sum(np.square(centered), axis=1)))
    if np.isfinite(result):
        return result

    scale = float(np.max(np.abs(points)))
    scaled_points = points / scale
    scaled_centered = scaled_points - scaled_points.mean(axis=0)
    scaled_dispersion = float(np.mean(np.sum(np.square(scaled_centered), axis=1)))
    return (scaled_dispersion * scale) * scale


def winner_radius(voters: ArrayLike | Electorate, policy: ArrayLike | PolicyOutcome) -> float:
    """Return the largest Euclidean distance from any voter to the realized policy."""
    positions = _point_array(voters, "voters")
    if isinstance(policy, PolicyOutcome):
        policy = policy.vector
    vector = np.asarray(policy, dtype=float)
    if vector.shape != (positions.shape[1],) or not np.all(np.isfinite(vector)):
        raise ValueError("policy must be a finite vector with the same dimensions as voters.")
    return float(np.max(np.hypot.reduce(positions - vector, axis=1)))


def dispersion(points: ArrayLike | Electorate | CandidateSet) -> float:
    """Return mean squared distance to the centroid of an electorate or slate.

    Each row has equal weight. A singleton has zero dispersion.
    """
    return _dispersion(_point_array(points, "points"))


def decompose_group_dispersion(
    voters: ArrayLike | Electorate,
    group_ids: ArrayLike | None = None,
) -> GroupDispersion:
    """Decompose voter dispersion using their group labels.

    Labels default to those stored on an Electorate. With no available labels,
    all voters form one group labeled None. Groups appear in order of first
    occurrence. Each unordered group pair appears once in that order.
    """
    positions = _point_array(voters, "voters")
    if group_ids is None and isinstance(voters, Electorate):
        group_ids = voters.group_ids
    labels = np.asarray(group_ids, dtype=object) if group_ids is not None else None
    indices_by_group: dict[Hashable, list[int]] = {}
    if labels is None:
        indices_by_group[None] = list(range(len(positions)))
    else:
        if labels.shape != (len(positions),):
            raise ValueError("group_ids must supply one label per voter.")
        for index, label in enumerate(labels):
            if not isinstance(label, Hashable) or label != label:
                raise ValueError("group_ids must be hashable labels with no NaN labels.")
            indices_by_group.setdefault(label, []).append(index)

    groups = []
    centroid_offsets = []
    origin = positions[0]
    coordinate_scale = float(np.max(np.abs(positions)))
    if coordinate_scale > np.finfo(float).max / (2 * len(positions)):
        origin = np.zeros_like(origin)
        shifted_positions = positions / coordinate_scale
    else:
        coordinate_scale = 1.0
        shifted_positions = positions - origin

    for label, indices in indices_by_group.items():
        points = positions[indices]
        centroid_offset = shifted_positions[indices].mean(axis=0)
        centroid_offsets.append(centroid_offset)
        groups.append(
            GroupDispersionComponent(
                group_id=label,
                size=len(indices),
                share=len(indices) / len(positions),
                centroid=tuple(map(float, (origin + centroid_offset) * coordinate_scale)),
                dispersion=_dispersion(points),
            )
        )

    pairs = []
    for first_index, second_index in combinations(range(len(groups)), 2):
        first, second = groups[first_index], groups[second_index]
        difference = centroid_offsets[first_index] - centroid_offsets[second_index]
        distance = float(np.hypot.reduce(difference)) * coordinate_scale
        pairs.append(
            GroupPairDispersion(
                group_a=first.group_id,
                group_b=second.group_id,
                distance=distance,
                contribution=first.share * second.share * distance * distance,
            )
        )
    return GroupDispersion(
        total=_dispersion(positions),
        within=sum((group.share * group.dispersion for group in groups), 0.0),
        between=sum((pair.contribution for pair in pairs), 0.0),
        groups=tuple(groups),
        pairs=tuple(pairs),
    )


def _platform_and_target_arrays(
    platforms: ArrayLike | CandidateSet,
    targets: ArrayLike | CandidateSet,
) -> tuple[np.ndarray, np.ndarray]:
    candidates = _point_array(platforms, "platforms")
    centroids = _point_array(targets, "targets")
    if candidates.shape != centroids.shape:
        raise ValueError("platforms and targets must have the same shape.")
    return candidates, centroids


def supporter_centroid_radius(
    platforms: ArrayLike | CandidateSet,
    targets: ArrayLike | CandidateSet,
) -> float:
    """Return the maximum distance from a platform to its own support target."""
    candidates, centroids = _platform_and_target_arrays(platforms, targets)
    return float(np.max(np.hypot.reduce(candidates - centroids, axis=1)))


def local_target_alignment(
    platforms: ArrayLike | CandidateSet,
    targets: ArrayLike | CandidateSet,
) -> float:
    """Return the smallest target alignment constant for this slate.

    This is the maximum ratio of target separation to platform separation
    among pairs with distinct platforms. Equal platforms with unequal targets
    yield infinity, since no finite constant satisfies the alignment condition.
    """
    candidates, centroids = _platform_and_target_arrays(platforms, targets)
    alignment = 0.0
    for index in range(len(candidates) - 1):
        platform_gaps = np.hypot.reduce(candidates[index + 1 :] - candidates[index], axis=1)
        target_gaps = np.hypot.reduce(centroids[index + 1 :] - centroids[index], axis=1)
        distinct = platform_gaps > 0
        if np.any(target_gaps[~distinct] > 0):
            return float("inf")
        ratios = target_gaps[distinct] / platform_gaps[distinct]
        alignment = max(alignment, float(np.max(ratios, initial=0.0)))
    return alignment


def cumulative_voter_travel(voter_path: ArrayLike | Sequence[Electorate]) -> np.ndarray:
    """Return each voter's total Euclidean travel along a sequence of states.

    Supply a (states, voters, dimensions) array or a sequence of Electorates.
    Voter rows must retain their order across states. A single state yields
    zero travel for every voter.
    """
    if isinstance(voter_path, Sequence) and voter_path and isinstance(voter_path[0], Electorate):
        voter_path = [state.preferences for state in voter_path]
    path = np.asarray(voter_path, dtype=float)
    if path.ndim != 3 or 0 in path.shape or not np.all(np.isfinite(path)):
        raise ValueError("voter_path must be a nonempty, finite (states, voters, dimensions) array.")
    return np.sum(np.hypot.reduce(np.diff(path, axis=0), axis=2), axis=0)
