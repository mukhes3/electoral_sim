"""Repeated elections under explicitly selected policies and feedback."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from operator import index
from typing import Callable, TypeAlias

import numpy as np
from numpy.typing import ArrayLike

from electoral_sim.ballots import BallotProfile
from electoral_sim.candidates import CandidateSet
from electoral_sim.electorate import Electorate
from electoral_sim.policy import PolicyDefinitionLike, extract_policy_outcome
from electoral_sim.systems import ElectoralSystem

from .feedback import (
    Bounds,
    DistanceResponse,
    _box,
    _candidate_positions,
    _check_membership,
    _voter_positions,
    candidate_step,
    supporter_centroids,
    voter_step,
)
from .geometry import (
    GroupDispersion,
    decompose_group_dispersion,
    dispersion,
    supporter_centroid_radius,
    winner_radius,
)
from .oracles import compare_policy_objectives


@dataclass(frozen=True, eq=False)
class PolicyDecision:
    """Implemented policy vector and optional indices of the elected candidates."""

    policy: np.ndarray
    winner_indices: tuple[int, ...] = ()

    def __post_init__(self):
        policy = np.array(self.policy, dtype=float, copy=True)
        if policy.ndim != 1 or policy.size == 0 or not np.isfinite(policy).all():
            raise ValueError("policy must be a nonempty finite 1D vector")
        policy.setflags(write=False)
        object.__setattr__(self, "policy", policy)
        object.__setattr__(self, "winner_indices", tuple(index(i) for i in self.winner_indices))


PolicySelector: TypeAlias = Callable[[Electorate, CandidateSet, int], PolicyDecision]
SupportRule: TypeAlias = Callable[[Electorate, CandidateSet], ArrayLike]


def ballot_policy_selector(
    system: ElectoralSystem,
    *,
    approval_threshold: float | None = None,
    policy_rule: PolicyDefinitionLike = "outcome",
) -> PolicySelector:
    """Make a selector using sincere ballots and the existing policy resolver."""

    def select(electorate, candidates, round_index):
        ballots = BallotProfile.from_preferences(electorate, candidates, approval_threshold)
        result = system.run(ballots, candidates)
        policy = extract_policy_outcome(result, candidates, policy_rule=policy_rule)
        return PolicyDecision(policy.vector, tuple(result.winner_indices))

    return select


def oracle_policy_selector(
    policies: CandidateSet | ArrayLike,
    objective: str,
    response: DistanceResponse,
    *,
    anchor_strength: float = 0.0,
    anchor: ArrayLike | None = None,
    bounds: Bounds = (0.0, 1.0),
) -> PolicySelector:
    """Make a selector that searches a fixed policy menu at each current state.

    Choose "coverage" or "disagreement". To forecast the trajectory's
    noiseless voter dynamics, use its response, anchor settings and bounds.
    """
    if objective not in ("coverage", "disagreement"):
        raise ValueError("objective must be 'coverage' or 'disagreement'")
    positions = policies.positions if isinstance(policies, CandidateSet) else policies
    menu = np.array(positions, dtype=float, copy=True)

    def select(electorate, candidates, round_index):
        comparison = compare_policy_objectives(
            electorate,
            menu,
            response,
            anchor_strength=anchor_strength,
            anchor=anchor,
            bounds=bounds,
        )
        policy = comparison.coverage if objective == "coverage" else comparison.disagreement
        return PolicyDecision(policy.policy)

    return select


@dataclass(frozen=True, eq=False)
class TrajectoryState:
    """Electorate and slate at the same time, before or after a round."""

    electorate: Electorate
    candidates: CandidateSet

    @property
    def disagreement(self) -> float:
        return dispersion(self.electorate)

    @property
    def platform_dispersion(self) -> float:
        return dispersion(self.candidates)

    @property
    def group_dispersion(self) -> GroupDispersion | None:
        if self.electorate.has_groups:
            return decompose_group_dispersion(self.electorate)
        return None


@dataclass(frozen=True)
class TrajectoryStep:
    """One round and its pre-update policy and supporter diagnostics."""

    round_index: int
    before: TrajectoryState
    decision: PolicyDecision
    after: TrajectoryState
    winner_radius: float
    supporter_centroid_radius: float | None

    @property
    def winner_labels(self) -> tuple[str, ...]:
        return tuple(self.before.candidates.labels[i] for i in self.decision.winner_indices)

    @property
    def voter_travel(self) -> np.ndarray:
        """Distance each voter actually moves in this round."""
        return np.hypot.reduce(
            self.after.electorate.preferences - self.before.electorate.preferences, axis=1
        )


@dataclass(frozen=True)
class Trajectory:
    """Initial state and ordered round records for an experiment."""

    initial: TrajectoryState
    steps: tuple[TrajectoryStep, ...]

    @property
    def final(self) -> TrajectoryState:
        return self.steps[-1].after if self.steps else self.initial

    @property
    def cumulative_voter_travel(self) -> np.ndarray:
        """Total distance traveled by each voter across all rounds."""
        travel = np.zeros(self.initial.electorate.n_voters)
        for step in self.steps:
            travel += step.voter_travel
        return travel

    @property
    def mean_voter_travel(self) -> float:
        return float(self.cumulative_voter_travel.mean())

    @property
    def group_mean_travel(self) -> dict[int, float]:
        """Average cumulative travel by fixed initial group ID, if present."""
        ids = self.initial.electorate.group_ids
        if ids is None:
            return {}
        travel = self.cumulative_voter_travel
        return {int(group): float(travel[ids == group].mean()) for group in np.unique(ids)}


@dataclass(frozen=True)
class PairedTrajectories:
    """Two trajectories from the same initial state and supplied shocks."""

    first: Trajectory
    second: Trajectory


def _shock_schedule(shocks, name, shape):
    if shocks is None:
        return None
    schedule = np.array(shocks, dtype=float, copy=True)
    if schedule.shape != shape or not np.isfinite(schedule).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return schedule


def run_trajectory(
    electorate: Electorate,
    candidates: CandidateSet,
    selector: PolicySelector,
    response: DistanceResponse,
    rounds: int,
    *,
    anchor_strength: float = 0.0,
    anchor: ArrayLike | None = None,
    voter_shocks: ArrayLike | None = None,
    candidate_response: DistanceResponse | None = None,
    support_rule: SupportRule | None = None,
    mean_reversion: float = 0.0,
    candidate_shocks: ArrayLike | None = None,
    bounds: Bounds = (0.0, 1.0),
    freeze_policy: bool = False,
) -> Trajectory:
    """Run repeated elections, with fixed voter and candidate row identities.

    The selector receives the pre-update electorate, slate, and zero-based
    round index. With freeze_policy=True, its first decision is replayed every
    round. The default anchor is the current electorate mean.

    Candidate movement requires both candidate_response and a support_rule
    returning per-voter candidate weights. The support rule and both updates
    use the same pre-update state. Supplying support_rule alone records the
    supporter radius on a fixed slate. Treat state passed to callbacks as
    read-only.

    Shock schedules have shape (rounds, people, dimensions), with people
    indexing voters or candidates, respectively. Omitted schedules are zero.
    """
    try:
        rounds = index(rounds)
    except TypeError as error:
        raise ValueError("rounds must be a nonnegative integer") from error
    if rounds < 0:
        raise ValueError("rounds must be a nonnegative integer")
    if not isinstance(electorate, Electorate) or not isinstance(candidates, CandidateSet):
        raise TypeError("run_trajectory requires an Electorate and a CandidateSet")
    voters = _voter_positions(electorate)
    platforms = _candidate_positions(candidates)
    if voters.shape[1] != platforms.shape[1]:
        raise ValueError("electorate and candidates must have the same dimensions")
    box = _box(bounds, voters.shape[1], unit_cube=True)
    _check_membership(voters, box, "electorate")
    _check_membership(platforms, box, "candidates")
    if candidate_response is not None and support_rule is None:
        raise ValueError("candidate movement requires a support_rule")
    if candidate_response is None and (candidate_shocks is not None or mean_reversion != 0.0):
        raise ValueError("candidate_shocks and mean_reversion require a candidate_response")
    voter_schedule = _shock_schedule(voter_shocks, "voter_shocks", (rounds, *voters.shape))
    candidate_schedule = _shock_schedule(
        candidate_shocks, "candidate_shocks", (rounds, *platforms.shape)
    )

    initial = TrajectoryState(deepcopy(electorate), deepcopy(candidates))
    state = initial
    steps = []
    for round_index in range(rounds):
        if freeze_policy and steps:
            decision = steps[0].decision
        else:
            decision = selector(state.electorate, state.candidates, round_index)
            if not isinstance(decision, PolicyDecision):
                raise TypeError("selector must return a PolicyDecision")
            if any(i < 0 or i >= candidates.n_candidates for i in decision.winner_indices):
                raise ValueError("selector returned a winner index outside the slate")

        radius = winner_radius(state.electorate, decision.policy)
        support_radius = None
        next_candidates = state.candidates
        if support_rule is not None:
            weights = support_rule(state.electorate, state.candidates)
            targets = supporter_centroids(state.electorate, weights)
            support_radius = supporter_centroid_radius(state.candidates, targets)
            if candidate_response is not None:
                next_candidates = candidate_step(
                    state.electorate,
                    state.candidates,
                    candidate_response,
                    support_weights=weights,
                    mean_reversion=mean_reversion,
                    shocks=None if candidate_schedule is None else candidate_schedule[round_index],
                    bounds=bounds,
                )
        if next_candidates is state.candidates:
            next_candidates = deepcopy(next_candidates)

        next_electorate = voter_step(
            state.electorate,
            decision.policy,
            response,
            anchor_strength=anchor_strength,
            anchor=anchor,
            shocks=None if voter_schedule is None else voter_schedule[round_index],
            bounds=bounds,
        )
        after = TrajectoryState(next_electorate, next_candidates)
        steps.append(TrajectoryStep(round_index, state, decision, after, radius, support_radius))
        state = after

    return Trajectory(initial, tuple(steps))


def compare_trajectories(
    electorate: Electorate,
    candidates: CandidateSet,
    first_selector: PolicySelector,
    second_selector: PolicySelector,
    response: DistanceResponse,
    rounds: int,
    *,
    freeze_first_policy: bool = False,
    freeze_second_policy: bool = False,
    **options,
) -> PairedTrajectories:
    """Compare selectors from a common start under shared feedback settings.

    Each arm selects policies on its own current state. Supply the same
    voter- and candidate-shock schedules through the options of
    run_trajectory. Use the freeze flags to replay either arm's first
    implemented policy as a fixed-policy baseline.
    """
    first = run_trajectory(
        electorate, candidates, first_selector, response, rounds,
        freeze_policy=freeze_first_policy, **options,
    )
    second = run_trajectory(
        electorate, candidates, second_selector, response, rounds,
        freeze_policy=freeze_second_policy, **options,
    )
    return PairedTrajectories(first, second)
