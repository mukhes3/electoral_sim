"""Tests for paired repeated-election experiments through the public API."""

import numpy as np
import pytest

from electoral_sim.candidates import CandidateSet
from electoral_sim.dynamics import (
    PolicyDecision,
    ballot_policy_selector,
    compare_trajectories,
    nearest_support_weights,
    oracle_policy_selector,
    run_trajectory,
)
from electoral_sim.electorate import Electorate
from electoral_sim.systems import Plurality


def test_ballot_adapter_separates_elected_candidates_from_implemented_policy():
    voters = Electorate(np.array([[0.1], [0.3], [0.9]]))
    slate = CandidateSet(np.array([[0.0], [1.0]]), ["Left", "Right"])

    def resolve_policy(result, candidates):
        return np.array([0.7])

    run = run_trajectory(
        voters, slate, ballot_policy_selector(Plurality(), policy_rule=resolve_policy),
        lambda distances: 0.5, rounds=1,
    )

    step = run.steps[0]
    assert step.decision.winner_indices == (0,)
    assert step.winner_labels == ("Left",)
    np.testing.assert_allclose(step.decision.policy, [0.7])
    np.testing.assert_allclose(run.final.electorate.preferences, [[0.4], [0.5], [0.8]])
    assert step.winner_radius == pytest.approx(0.6)


def test_candidate_and_voter_moves_use_the_same_pre_update_state():
    voters = Electorate(
        np.array([[0.0], [0.8]]),
        dim_names=["issue"],
        group_ids=np.array([3, 8]),
        group_names={3: "Left camp", 8: "Right camp"},
    )
    slate = CandidateSet(np.array([[0.0], [1.0]]), ["Left", "Right"])
    run = run_trajectory(
        voters, slate, ballot_policy_selector(Plurality()), lambda distances: 0.5, rounds=1,
        candidate_response=lambda distances: 1.0,
        support_rule=nearest_support_weights,
    )

    np.testing.assert_allclose(run.final.electorate.preferences, [[0.0], [0.4]])
    np.testing.assert_allclose(run.final.candidates.positions, [[0.0], [0.8]])
    assert run.final.candidates.labels == slate.labels
    assert run.final.electorate.dim_names == voters.dim_names
    assert run.final.electorate.group_names == voters.group_names
    assert run.steps[0].supporter_centroid_radius == pytest.approx(0.2)
    assert run.final.group_dispersion.between == pytest.approx(0.04)
    np.testing.assert_allclose(voters.preferences, [[0.0], [0.8]])
    np.testing.assert_allclose(slate.positions, [[0.0], [1.0]])


def test_shocks_pair_by_round_and_row_and_frozen_policy_is_selected_once():
    voters = Electorate(np.array([[0.3], [0.5]]), group_ids=np.array([3, 8]))
    slate = CandidateSet(np.array([[0.0], [1.0]]), ["Left", "Right"])
    shocks = np.array([[[0.1], [-0.1]], [[-0.1], [0.1]]])
    slate_shocks = np.array([[[0.1], [-0.1]], [[-0.1], [0.1]]])
    calls = []

    def select(electorate, candidates, round_index):
        calls.append(round_index)
        return PolicyDecision(candidates.positions[round_index], (round_index,))

    paired = compare_trajectories(
        voters, slate, select, select, lambda distances: 0.0, rounds=2,
        voter_shocks=shocks,
        support_rule=nearest_support_weights,
        candidate_response=lambda distances: 0.0,
        candidate_shocks=slate_shocks,
        freeze_second_policy=True,
    )

    assert calls == [0, 1, 0]
    np.testing.assert_allclose(paired.first.steps[1].decision.policy, [0.9])
    assert paired.second.steps[1].decision.winner_indices == (0,)
    np.testing.assert_allclose(paired.second.steps[1].decision.policy, [0.0])
    for first_step, second_step in zip(paired.first.steps, paired.second.steps):
        np.testing.assert_allclose(
            first_step.after.electorate.preferences, second_step.after.electorate.preferences
        )
        np.testing.assert_allclose(
            first_step.after.candidates.positions, second_step.after.candidates.positions
        )
        assert not np.shares_memory(
            first_step.after.electorate.preferences, second_step.after.electorate.preferences
        )
    np.testing.assert_allclose(paired.first.final.electorate.preferences, voters.preferences)
    np.testing.assert_allclose(paired.first.cumulative_voter_travel, [0.2, 0.2])
    assert paired.second.group_mean_travel == pytest.approx({3: 0.2, 8: 0.2})


def test_oracle_selectors_and_zero_round_summary():
    voters = Electorate(np.array([[0.0], [1.0]]))
    slate = CandidateSet(np.array([[0.0], [0.5], [1.0]]), ["Left", "Middle", "Right"])

    def response(distances):
        return 0.2 + 0.2 * distances

    coverage = oracle_policy_selector(slate.positions, "coverage", response)
    disagreement = oracle_policy_selector(slate.positions, "disagreement", response)
    paired = compare_trajectories(voters, slate, coverage, disagreement, response, rounds=1)
    np.testing.assert_allclose(paired.first.steps[0].decision.policy, [0.5])
    np.testing.assert_allclose(paired.second.steps[0].decision.policy, [0.0])
    assert paired.first.final.disagreement == pytest.approx(0.1225)
    assert paired.second.final.disagreement == pytest.approx(0.09)

    initial_only = run_trajectory(voters, slate, coverage, response, rounds=0)
    assert initial_only.final is initial_only.initial
    assert initial_only.mean_voter_travel == 0.0
    assert initial_only.group_mean_travel == {}
    with pytest.raises(ValueError, match="voter_shocks"):
        run_trajectory(voters, slate, coverage, response, rounds=2, voter_shocks=np.zeros((2, 2)))
