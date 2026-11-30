import numpy as np
import pytest

from electoral_sim.candidates import CandidateSet
from electoral_sim.dynamics.feedback import (
    candidate_step,
    gaussian_support_weights,
    nearest_support_weights,
    supporter_centroids,
    voter_step,
)
from electoral_sim.dynamics.oracles import compare_policy_objectives
from electoral_sim.electorate import Electorate
from electoral_sim.policy import PolicyOutcome


def test_voter_step_applies_signed_response_and_projects_after_shocks():
    start = Electorate(
        np.array([[0.2, 0.8], [0.8, 0.2]]),
        dim_names=["economic", "social"],
        group_ids=np.array([8, 1]),
        group_names={8: "left", 1: "right"},
    )
    policy = PolicyOutcome(np.array([0.5, 0.5]), system_name="Example")

    def response(distances):
        np.testing.assert_allclose(distances, np.sqrt([0.18, 0.18]))
        return np.array([-1.0, -0.5])

    updated = voter_step(
        start, policy, response, anchor_strength=0.2, anchor=[0.6, 0.4],
        shocks=[[0.05, -0.04], [0.30, -0.03]],
    )

    assert isinstance(updated, Electorate)
    np.testing.assert_allclose(updated.preferences, [[0.03, 0.98], [1.0, 0.06]])
    np.testing.assert_array_equal(start.preferences, [[0.2, 0.8], [0.8, 0.2]])
    np.testing.assert_array_equal(updated.group_ids, start.group_ids)
    assert updated.dim_names == start.dim_names
    assert updated.group_names == start.group_names
    assert not np.shares_memory(updated.group_ids, start.group_ids)


def test_voter_anchor_defaults_to_current_mean_within_custom_box():
    start = [[-1.0, 4.0], [1.0, 2.0]]
    updated = voter_step(
        start, [0.0, 3.0], lambda distances: 0.0,
        anchor_strength=0.5, bounds=([-1.0, 2.0], [1.0, 4.0]),
    )

    np.testing.assert_allclose(updated, [[-0.5, 3.5], [0.5, 2.5]])


def test_nearest_assignment_and_unsupported_candidate_use_electorate_mean():
    voters = np.array([[0.0], [1.0]])
    slate = CandidateSet(np.array([[0.2], [0.8], [0.8]]), ["A", "B", "C"])
    weights = nearest_support_weights(voters, slate)

    np.testing.assert_array_equal(weights, [[1, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(supporter_centroids(voters, weights), [[0.0], [1.0], [0.5]])
    updated = candidate_step(
        voters, slate, lambda distances: 0.5, support_weights=weights, mean_reversion=0.2,
        shocks=[[0.0], [0.0], [0.5]],
    )

    assert isinstance(updated, CandidateSet)
    np.testing.assert_allclose(updated.positions, [[0.16], [0.84], [1.0]])
    assert updated.labels == ["A", "B", "C"]
    np.testing.assert_array_equal(slate.positions, [[0.2], [0.8], [0.8]])


def test_gaussian_support_uses_squared_distances_and_normalizes_per_voter():
    voters = np.array([[0.0], [0.5], [1.0]])
    candidates = np.array([[0.25], [0.75]])
    weights = gaussian_support_weights(voters, candidates, 0.5)
    expected = np.exp(-((voters - candidates.T) / 0.5) ** 2)
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(weights, expected)
    np.testing.assert_allclose(weights.sum(axis=1), [1.0, 1.0, 1.0])

    sharp = gaussian_support_weights(voters, candidates, 1e-200)
    np.testing.assert_array_equal(sharp, [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])


def test_supporter_centroids_renormalize_float32_weights():
    voters = np.array([[0.0], [1.0]])
    weights = np.array([[0.2, 0.8], [0.9, 0.1]], dtype=np.float32)
    normalized = weights.astype(float) / weights.sum(axis=1, dtype=float, keepdims=True)
    expected = (normalized[1] / normalized.sum(axis=0))[:, None]

    np.testing.assert_allclose(supporter_centroids(voters, weights), expected, rtol=0, atol=1e-15)


def test_finite_menu_returns_scores_and_lexicographic_ties_on_same_state():
    electorate = [[0.0], [0.0], [1.0]]
    menu = [[1.0], [0.5], [0.0], [0.0]]
    comparison = compare_policy_objectives(electorate, menu, lambda d: 0.2 + 0.2 * d)

    np.testing.assert_array_equal(comparison.coverage.policy, [0.5])
    np.testing.assert_array_equal(comparison.disagreement.policy, [0.0])
    assert comparison.coverage.radius == pytest.approx(0.5)
    assert comparison.coverage.next_disagreement == pytest.approx(49 / 450)
    assert comparison.disagreement.radius == pytest.approx(1.0)
    assert comparison.disagreement.next_disagreement == pytest.approx(0.08)
    assert len(comparison.coverage_ties) == 1
    np.testing.assert_array_equal([score.policy for score in comparison.disagreement_ties], [[0.0], [1.0]])
    np.testing.assert_array_equal([score.policy for score in comparison.evaluations], [[0.0], [0.5], [1.0]])


def test_finite_menu_forecast_uses_box_projection_even_without_shocks():
    comparison = compare_policy_objectives(
        [[0.25], [0.75]], [[0.5], [0.0]], lambda distances: -2.0,
    )
    assert comparison.coverage.next_disagreement == pytest.approx(0.25)
    assert comparison.disagreement.next_disagreement == pytest.approx(0.015625)
    np.testing.assert_array_equal(comparison.disagreement.policy, [0.0])


@pytest.mark.parametrize(
    ("operation", "error"),
    [
        (lambda: voter_step([[0.2]], [1.1], lambda distances: 0.0), "Policy"),
        (lambda: voter_step([[0.2]], [0.5], lambda distances: [[0.5]]), "one rate per distance"),
        (lambda: voter_step([[0.2]], [0.5], lambda distances: 0.0, shocks=[0.0]), "Shocks"),
        (lambda: voter_step(Electorate(np.array([[0.2]])), [0.5], lambda distances: 0.0, bounds=(-1, 1)),
         "within"),
        (lambda: compare_policy_objectives([[0.2]], [[0.5, 0.5]], lambda distances: 0.0), "dimensions"),
        (lambda: compare_policy_objectives([[0.2]], [[1.1]], lambda distances: 0.0), "Menu policies"),
        (lambda: gaussian_support_weights([[0.2]], [[0.1]], 0.0), "Bandwidth"),
        (lambda: supporter_centroids([[0.2]], [[1.1, -0.1]]), "nonnegative"),
        (lambda: supporter_centroids([[0.2]], [[0.2, 0.1]]), "summing to one"),
        (lambda: candidate_step([[0.2]], [[0.1]], lambda gaps: 0.5, support_weights=[[0.5, 0.5]]),
         "one column"),
    ],
)
def test_feedback_validates_domains_and_shapes(operation, error):
    with pytest.raises(ValueError, match=error):
        operation()
