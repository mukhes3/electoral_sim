"""One-round factors and finite-horizon bounds for election feedback."""
from __future__ import annotations

import math
import operator
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class GridObjectiveErrorBounds:
    """Additive upper bounds for the radius and next-round standard deviation."""

    winner_radius: float
    disagreement_sd: float


def _finite(value: float, name: str) -> float:
    if np.ndim(value) != 0:
        raise ValueError(f"{name} must be a finite scalar.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite scalar.") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite scalar.")
    return number


def _nonnegative(value: float, name: str) -> float:
    number = _finite(value, name)
    if number < 0:
        raise ValueError(f"{name} must be nonnegative.")
    return number


def winner_radius_factor(radius: float, *, eta_min: float, eta_lipschitz: float) -> float:
    """Return the voter bound factor for response toward a common policy.

    The rate has a positive lower bound eta_min, an upper bound below one
    and Lipschitz constant eta_lipschitz on the occupied distance range.
    Euclidean projection onto a closed convex policy space is nonexpansive.
    """
    radius = _nonnegative(radius, "radius")
    eta_min = _finite(eta_min, "eta_min")
    eta_lipschitz = _nonnegative(eta_lipschitz, "eta_lipschitz")
    if not 0 < eta_min < 1:
        raise ValueError("eta_min must lie strictly between zero and one.")
    return 1.0 - eta_min + eta_lipschitz * radius


def occupied_distance_factor(
    distances: ArrayLike,
    response: float | Callable[[np.ndarray], ArrayLike],
    *,
    anchor_strength: float = 0.0,
) -> float:
    """Return the voter bound factor obtained from the occupied distances.

    Supply a constant response or a vectorized function of the distinct
    distances. A scalar function result is broadcast. The policy, common
    anchor, anchor strength and response stay fixed in the pair comparison.
    The result is the pre-projection Lipschitz constant on the union of
    full spheres at these distances from the policy. Empty maxima are zero.
    """
    radii = np.asarray(distances, dtype=float)
    if radii.ndim != 1 or radii.size == 0 or not np.all(np.isfinite(radii)) or np.any(radii < 0):
        raise ValueError("distances must be a nonempty vector of finite nonnegative values.")
    radii = np.unique(radii)
    anchor_strength = _finite(anchor_strength, "anchor_strength")
    if callable(response):
        rates = np.asarray(response(radii), dtype=float)
        if rates.shape not in ((), radii.shape):
            raise ValueError("response must return a scalar or one rate per distance.")
        if not np.all(np.isfinite(rates)):
            raise ValueError("response rates must be finite.")
        rates = np.broadcast_to(rates, radii.shape)
    else:
        rates = np.full(radii.shape, _finite(response, "response"))

    residual = 1.0 - anchor_strength - rates
    angular = np.max(np.abs(residual[radii > 0]), initial=0.0)
    # Use the equivalent secant below to avoid subtracting nearly equal
    # signed residual radii when two occupied radii are close.
    radial = residual[1:].copy()
    positive_lower_radius = radii[:-1] > 0
    relative_lower_radius = radii[:-1][positive_lower_radius] / np.diff(radii)[positive_lower_radius]
    rate_difference = rates[:-1][positive_lower_radius] - rates[1:][positive_lower_radius]
    radial[positive_lower_radius] += relative_lower_radius * rate_difference
    return float(max(angular, np.max(np.abs(radial), initial=0.0)))


def expected_dispersion_bound(
    current_dispersion: float,
    factor: float,
    *,
    shock_second_moment: float = 0.0,
) -> float:
    """Return the conditional upper bound on next-round mean squared dispersion.

    The factor bounds deterministic pairwise distances at the current state.
    Additive shocks have conditional mean zero given that state and policy,
    and shock_second_moment bounds their average conditional squared norm.
    Apply shocks before Euclidean projection onto a closed convex set.
    """
    current_dispersion = _nonnegative(current_dispersion, "current_dispersion")
    factor = _nonnegative(factor, "factor")
    shock_second_moment = _nonnegative(shock_second_moment, "shock_second_moment")
    return factor * (factor * current_dispersion) + shock_second_moment


def finite_horizon_disagreement_bound(
    initial_dispersion: float,
    horizon: int,
    *,
    uniform_factor: float,
    shock_second_moment: float = 0.0,
) -> float:
    """Return a bound on expected voter dispersion after horizon updates.

    Use expected initial dispersion when the initial state is random. The
    deterministic uniform_factor must bound every round's pre-shock factor
    almost surely, with the same shock assumptions as the one-round bound.
    """
    initial_dispersion = _nonnegative(initial_dispersion, "initial_dispersion")
    uniform_factor = _nonnegative(uniform_factor, "uniform_factor")
    shock_second_moment = _nonnegative(shock_second_moment, "shock_second_moment")
    if uniform_factor >= 1:
        raise ValueError("uniform_factor must be strictly less than one.")
    if isinstance(horizon, (bool, np.bool_)):
        raise ValueError("horizon must be a nonnegative integer.")
    try:
        horizon = operator.index(horizon)
    except TypeError as error:
        raise ValueError("horizon must be a nonnegative integer.") from error
    if horizon < 0:
        raise ValueError("horizon must be a nonnegative integer.")
    if horizon == 0:
        return initial_dispersion
    if uniform_factor == 0:
        return shock_second_moment
    log_decay = 2 * horizon * math.log(uniform_factor)
    denominator = (1.0 - uniform_factor) * (1.0 + uniform_factor)
    noise_multiplier = -math.expm1(log_decay) / denominator
    return math.exp(log_decay) * initial_dispersion + noise_multiplier * shock_second_moment


def noiseless_pathwise_bound(initial_dispersion: float, factors: ArrayLike) -> float:
    """Return the bound from the realized pre-update factors on a noiseless path.

    A factor can exceed one. The empty product at horizon zero returns the
    initial dispersion. For noisy trajectories use an expectation bound
    with its corresponding hypotheses.
    """
    initial_dispersion = _nonnegative(initial_dispersion, "initial_dispersion")
    factors = np.asarray(factors, dtype=float)
    if factors.ndim != 1 or not np.all(np.isfinite(factors)) or np.any(factors < 0):
        raise ValueError("factors must be a vector of finite nonnegative values.")
    if initial_dispersion == 0 or np.any(factors == 0):
        return 0.0

    # Track the product's binary exponent separately so a large factor
    # followed by a small one can leave a finite final bound.
    mantissa, exponent = math.frexp(initial_dispersion)
    for factor in factors:
        coefficient, coefficient_exponent = math.frexp(factor)
        mantissa, shift = math.frexp(mantissa * coefficient * coefficient)
        exponent += 2 * coefficient_exponent + shift
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError:
        return math.inf


def candidate_dispersion_factor(
    radius: float,
    *,
    slate_pull: float,
    response_min: float,
    response_max: float,
    response_lipschitz: float,
    alignment: float,
) -> float:
    """Return the candidate pairwise factor from the support radius.

    Each candidate moves toward its own target at a response rate in the
    supplied interval and toward a common point with coefficient slate_pull.
    Response is Lipschitz in distance to the target. Alignment bounds the
    ratio of target separation to platform separation for the current slate.
    """
    radius = _nonnegative(radius, "radius")
    slate_pull = _nonnegative(slate_pull, "slate_pull")
    response_min = _finite(response_min, "response_min")
    response_max = _finite(response_max, "response_max")
    response_lipschitz = _nonnegative(response_lipschitz, "response_lipschitz")
    alignment = _nonnegative(alignment, "alignment")
    if not 0 <= response_min <= response_max <= 1:
        raise ValueError("response bounds must satisfy 0 <= response_min <= response_max <= 1.")
    kappa = max(abs(1.0 - slate_pull - response_min), abs(1.0 - slate_pull - response_max))
    return kappa + response_max * alignment + response_lipschitz * (1.0 + alignment) * radius


def gaussian_alignment_bound(diameter: float, bandwidth: float) -> float:
    """Return an alignment bound for row-normalized Gaussian support weights.

    Weights are proportional to exp(-squared_distance / bandwidth**2)
    within each voter's row for a fixed slate. Diameter may be any upper
    bound on the Euclidean diameter of the electorate.
    """
    diameter = _nonnegative(diameter, "diameter")
    bandwidth = _finite(bandwidth, "bandwidth")
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive.")
    ratio = diameter / bandwidth
    return (0.5 * ratio) * ratio


def grid_objective_error_bounds(
    covering_radius: float,
    *,
    max_response: float,
    response_lipschitz: float,
    diameter: float,
) -> GridObjectiveErrorBounds:
    """Bound the minima's excess on a finite grid over the full policy space.

    Covering radius and diameter refer to the compact convex policy space.
    As the policy varies, hold the electorate, common anchor, anchor
    strength and distance-response function fixed. Supply a magnitude
    bound and Lipschitz constant for the response on the distance range.
    The disagreement error applies to zero-shock post-projection standard
    deviation, the square root of voter dispersion.
    """
    covering_radius = _nonnegative(covering_radius, "covering_radius")
    max_response = _nonnegative(max_response, "max_response")
    response_lipschitz = _nonnegative(response_lipschitz, "response_lipschitz")
    diameter = _nonnegative(diameter, "diameter")
    return GridObjectiveErrorBounds(
        winner_radius=covering_radius,
        disagreement_sd=(max_response + response_lipschitz * diameter) * covering_radius,
    )
