"""Finite-menu policy objectives evaluated on a common electorate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from electoral_sim.candidates import CandidateSet
from electoral_sim.electorate import Electorate

from .feedback import (
    Bounds,
    DistanceResponse,
    _advance_voters,
    _check_membership,
    _matrix,
    _voter_inputs,
)
from .geometry import dispersion


@dataclass(frozen=True, eq=False)
class PolicyEvaluation:
    """Coverage radius and zero-shock next voter disagreement at one policy."""

    policy: np.ndarray
    radius: float
    next_disagreement: float


@dataclass(frozen=True)
class PolicyObjectiveComparison:
    """Selected evaluations, all menu scores, and the full sets of minimizers."""

    coverage: PolicyEvaluation
    disagreement: PolicyEvaluation
    evaluations: tuple[PolicyEvaluation, ...]
    coverage_ties: tuple[PolicyEvaluation, ...]
    disagreement_ties: tuple[PolicyEvaluation, ...]


def compare_policy_objectives(
    electorate: Electorate | ArrayLike,
    policies: CandidateSet | ArrayLike,
    response: DistanceResponse,
    *,
    anchor_strength: float = 0.0,
    anchor: ArrayLike | None = None,
    bounds: Bounds = (0.0, 1.0),
) -> PolicyObjectiveComparison:
    """Minimize radius and projected next-round dispersion on a finite menu.

    Both objectives are evaluated at the input electorate. The variance
    forecast sets shocks to zero and uses the same common anchor for all
    menu points. The scores and tie sets list distinct policy vectors in
    lexicographic order. Each selection takes the first point among exactly
    equal computed minima.
    """
    voters, anchor_move, box = _voter_inputs(electorate, anchor_strength, anchor, bounds)
    positions = policies.positions if isinstance(policies, CandidateSet) else policies
    menu = _matrix(positions, "Policy menu")
    if menu.shape[1] != voters.shape[1]:
        raise ValueError("Policy menu and voter dimensions must match.")
    _check_membership(menu, box, "Menu policies")

    evaluations = []
    for policy in np.unique(menu, axis=0):
        moved, radius = _advance_voters(voters, policy, response, anchor_move, None, box)
        policy.setflags(write=False)
        evaluations.append(PolicyEvaluation(policy, radius, dispersion(moved)))

    min_radius = min(evaluation.radius for evaluation in evaluations)
    min_disagreement = min(evaluation.next_disagreement for evaluation in evaluations)
    coverage_ties = tuple(evaluation for evaluation in evaluations if evaluation.radius == min_radius)
    disagreement_ties = tuple(
        evaluation for evaluation in evaluations if evaluation.next_disagreement == min_disagreement
    )
    return PolicyObjectiveComparison(
        coverage=coverage_ties[0],
        disagreement=disagreement_ties[0],
        evaluations=tuple(evaluations),
        coverage_ties=coverage_ties,
        disagreement_ties=disagreement_ties,
    )


__all__ = [
    "PolicyEvaluation",
    "PolicyObjectiveComparison",
    "compare_policy_objectives",
]
