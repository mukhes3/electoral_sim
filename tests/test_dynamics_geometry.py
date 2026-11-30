import math

import numpy as np
import pytest

from electoral_sim.candidates import fixed_candidates
from electoral_sim.dynamics.bounds import (
    candidate_dispersion_factor,
    expected_dispersion_bound,
    finite_horizon_disagreement_bound,
    gaussian_alignment_bound,
    grid_objective_error_bounds,
    noiseless_pathwise_bound,
    occupied_distance_factor,
    winner_radius_factor,
)
from electoral_sim.dynamics.geometry import (
    cumulative_voter_travel,
    decompose_group_dispersion,
    dispersion,
    local_target_alignment,
    supporter_centroid_radius,
    winner_radius,
)
from electoral_sim.electorate import Electorate
from electoral_sim.policy import PolicyOutcome


def test_geometry_uses_euclidean_population_dispersion_and_resolved_policy():
    electorate = Electorate(np.array([[0.0, 0.0], [1.0, 1.0]]))
    slate = fixed_candidates([[0.0, 0.0], [1.0, 1.0]])
    policy = PolicyOutcome(np.array([0.5, 0.5]), "test")

    assert dispersion(electorate) == pytest.approx(0.5)
    assert dispersion(slate) == pytest.approx(0.5)
    assert dispersion([[0.5, 0.5]]) == 0
    assert winner_radius(electorate, policy) == pytest.approx(math.sqrt(0.5))
    assert winner_radius(electorate, [0, 0]) == pytest.approx(math.sqrt(2))


def test_group_decomposition_retains_each_centroid_gap_and_contribution():
    voters = [[0.0], [4.0], [2.0], [6.0], [3.0]]
    result = decompose_group_dispersion(voters, ["left", "right", "left", "right", "bridge"])

    assert (result.total, result.within, result.between) == pytest.approx((4.0, 0.8, 3.2))
    left, right, bridge = result.groups
    assert (left.group_id, left.size, left.centroid, left.dispersion) == ("left", 2, (1.0,), 1.0)
    assert (right.group_id, right.size, right.centroid, right.dispersion) == ("right", 2, (5.0,), 1.0)
    assert (bridge.group_id, bridge.size, bridge.centroid, bridge.dispersion) == ("bridge", 1, (3.0,), 0.0)
    assert [group.share for group in result.groups] == pytest.approx([0.4, 0.4, 0.2])
    assert [(pair.group_a, pair.group_b) for pair in result.pairs] == [
        ("left", "right"), ("left", "bridge"), ("right", "bridge"),
    ]
    assert [pair.distance for pair in result.pairs] == [4.0, 2.0, 2.0]
    assert [pair.contribution for pair in result.pairs] == pytest.approx([2.56, 0.32, 0.32])


def test_group_decomposition_uses_metadata_or_a_single_unlabeled_group():
    electorate = Electorate(np.array([[0.0], [1.0]]), group_ids=[4, 1])
    result = decompose_group_dispersion(electorate)
    assert [group.group_id for group in result.groups] == [4, 1]
    assert result.within == 0
    assert result.between == pytest.approx(0.25)

    single = decompose_group_dispersion(electorate, ["all", "all"])
    assert single.total == single.within
    assert single.between == 0
    assert single.pairs == ()
    assert decompose_group_dispersion(electorate.preferences).groups[0].group_id is None


def test_dispersion_and_between_group_gap_stay_stable_under_translation():
    base = float(2**53)
    result = decompose_group_dispersion([[base], [base], [base + 2], [base + 4]], [0, 0, 1, 1])

    assert result.total == 2.75
    assert result.within == 0.5
    assert result.between == 2.25
    assert result.pairs[0].distance == 3.0

    voters = np.zeros((100, 1))
    voters[-1, 0] = 2e154
    assert dispersion(voters) == pytest.approx(3.96e306)

    wide = decompose_group_dispersion([[-1e308], [1e308]], [0, 1])
    assert wide.within == 0.0
    assert wide.between == wide.total == math.inf
    assert [group.centroid for group in wide.groups] == [(-1e308,), (1e308,)]


def test_travel_tracks_each_round_and_accepts_electorate_snapshots():
    path = np.array([[[0.0], [1.0]], [[0.5], [0.5]], [[0.0], [0.75]]])
    assert np.array_equal(cumulative_voter_travel(path), [1.0, 0.75])
    assert np.array_equal(cumulative_voter_travel([Electorate(x) for x in path]), [1.0, 0.75])
    assert np.array_equal(cumulative_voter_travel(path[:1]), [0.0, 0.0])


def test_support_radius_and_local_alignment():
    slate = fixed_candidates([[0.0, 0.0], [0.5, 0.0], [0.5, 0.0]])
    targets = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]]

    assert supporter_centroid_radius(slate, targets) == 0.5
    assert local_target_alignment(slate, targets) == 2.0
    assert local_target_alignment([[0.0]], [[1.0]]) == 0.0
    assert math.isinf(local_target_alignment(slate, [[0, 0], [1, 0], [0, 1]]))


def test_occupied_factor_uses_signed_residuals_and_unique_distances():
    def response(radii):
        assert np.array_equal(radii, [0.0, 1.0, 2.0])
        return np.array([0.3, 1.5, 0.8])

    assert occupied_distance_factor([2.0, 0.0, 1.0, 1.0], response) == pytest.approx(0.9)
    assert occupied_distance_factor([0.0, 2.0], 0.2, anchor_strength=0.3) == pytest.approx(0.5)
    assert occupied_distance_factor([1.0, 2.0], lambda radii: 0.2) == pytest.approx(0.8)
    assert occupied_distance_factor([0.0, 0.0], 0.3) == 0
    assert occupied_distance_factor([1.0, 1.0], 1.5) == 0.5

    # Changes in response at next-adjacent floating-point radii can matter.
    radii = [0.5, np.nextafter(0.5, np.inf)]
    assert occupied_distance_factor(radii, lambda r: [0.25, np.nextafter(0.25, 0.0)]) == 0.875


def test_signed_factor_bounds_projected_pair_dispersion():
    voters = np.array([[0.5, 0.5], [0.7, 0.5], [0.5, 0.9], [0.1, 0.5]])
    policy = np.array([0.5, 0.5])
    anchor = np.array([0.2, 0.3])
    anchor_strength = 0.1
    distances = np.linalg.norm(voters - policy, axis=1)

    def response(radii):
        return 1.3 - 2 * radii

    factor = occupied_distance_factor(distances, response, anchor_strength=anchor_strength)
    updates = voters + anchor_strength * (anchor - voters) + response(distances)[:, None] * (policy - voters)

    assert dispersion(np.clip(updates, 0, 1)) <= expected_dispersion_bound(dispersion(voters), factor)


def test_one_round_and_noiseless_pathwise_bounds():
    factor = winner_radius_factor(0.4, eta_min=0.3, eta_lipschitz=0.5)
    assert factor == pytest.approx(0.9)
    assert expected_dispersion_bound(0.3, factor, shock_second_moment=0.01) == pytest.approx(0.253)
    assert noiseless_pathwise_bound(0.2, [0.5, 2.0, 0.25]) == pytest.approx(0.0125)
    assert noiseless_pathwise_bound(0.2, [1e200, 1e-200]) == pytest.approx(0.2)
    assert noiseless_pathwise_bound(0.2, []) == 0.2
    assert noiseless_pathwise_bound(0.2, [1e200, 0]) == 0


def test_finite_horizon_matches_the_recurrence_even_near_one():
    initial = 0.1
    moment = 0.001
    factor = np.nextafter(1.0, 0.0)
    expected = initial
    for _ in range(30):
        expected = expected_dispersion_bound(expected, factor, shock_second_moment=moment)

    assert finite_horizon_disagreement_bound(
        initial, 30, uniform_factor=factor, shock_second_moment=moment,
    ) == pytest.approx(expected, rel=1e-14)
    assert finite_horizon_disagreement_bound(initial, 0, uniform_factor=0.0) == initial
    assert finite_horizon_disagreement_bound(
        initial, 3, uniform_factor=0.0, shock_second_moment=moment,
    ) == moment


def test_candidate_factor_and_grid_errors():
    assert candidate_dispersion_factor(
        0.2,
        slate_pull=0.1,
        response_min=0.2,
        response_max=0.4,
        response_lipschitz=0.25,
        alignment=0.5,
    ) == pytest.approx(0.975)
    assert gaussian_alignment_bound(2.0, 1.0) == 2.0
    grid = grid_objective_error_bounds(0.1, max_response=0.5, response_lipschitz=0.2, diameter=2)
    assert (grid.winner_radius, grid.disagreement_sd) == pytest.approx((0.1, 0.09))


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: winner_radius([[0.0, 0.0]], [0.0]), "same dimensions"),
        (lambda: dispersion(np.empty((0, 1))), "nonempty"),
        (lambda: dispersion([[np.nan]]), "finite"),
        (lambda: decompose_group_dispersion([[0.0], [1.0]], [0]), "one label"),
        (lambda: decompose_group_dispersion([[0.0]], [np.nan]), "NaN"),
        (lambda: supporter_centroid_radius([[0.0], [1.0]], [[0.0]]), "same shape"),
        (lambda: cumulative_voter_travel([[0.0]]), "states, voters, dimensions"),
        (lambda: occupied_distance_factor([-1.0], 0.4), "nonnegative"),
        (lambda: occupied_distance_factor([1.0, 2.0], lambda r: [[0.3, 0.4]]), "one rate"),
        (lambda: occupied_distance_factor([1.0], lambda r: np.nan), "finite"),
        (lambda: winner_radius_factor(1.0, eta_min=0.0, eta_lipschitz=0.0), "strictly between"),
        (lambda: finite_horizon_disagreement_bound(0.1, 1, uniform_factor=1.0), "less than one"),
        (lambda: finite_horizon_disagreement_bound(0.1, 1.5, uniform_factor=0.8), "integer"),
        (lambda: noiseless_pathwise_bound(0.1, [-0.1]), "nonnegative"),
        (lambda: gaussian_alignment_bound(2.0, 0), "positive"),
    ],
)
def test_invalid_inputs_are_rejected(call, message):
    with pytest.raises(ValueError, match=message):
        call()
