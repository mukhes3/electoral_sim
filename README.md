# electoral-sim

A spatial voting simulator for comparing electoral systems under real-world-grounded electorate patterns.

Voter and candidate preferences are represented as vectors in `[0,1]^N`. The primary metric the simulator uses to judge how close each electoral system's outcome is to the **geometric median** of voter preferences — the central tendency most robust to outliers, although there are other metrics also available to use. 

The simulation framework as well as some experimental results can be found in the [Arxiv Preprint](https://arxiv.org/abs/2603.08752). Some of the results related to polarization dynamics developed using this repo can be found in [Arxiv Preprint](https://arxiv.org/abs/2604.19985).


---

## Implemented Electoral Systems

| System | Family |
|---|---|
| Plurality (FPTP) | Winner-take-all |
| Two-Round Runoff | Winner-take-all |
| Instant Runoff (IRV/RCV) | Ranked |
| Borda Count | Ranked/Scoring |
| Approval Voting | Approval |
| Score Voting | Scoring |
| Condorcet (Schulze) | Pairwise |
| Party-List PR (D'Hondt) | Proportional |
| Mixed Member Proportional (MMP) | Hybrid |
| Fractional Ballot (σ = 0.1, 0.3, 1.0) | Hypothetical benchmark |

The **Fractional Ballot** is a hypothetical system included as a theoretical benchmark. It is not currently implemented in any jurisdiction. Each voter's influence is distributed across candidates via a Boltzmann softmax over preference distances; see the paper for details.

## Scenarios

Thirteen real-world-grounded electorate archetypes, including a higher-dimensional primary case:

| # | Name | Real-world analogue |
|---|---|---|
| 1 | Unimodal Consensus | Nordic / consensus democracies |
| 2 | Polarized Bimodal | Contemporary USA, Brexit-era UK |
| 3 | Multimodal Fragmented | Netherlands, Israel, Italy |
| 4 | Dominant Party with Minorities | Japan (LDP), Hungary |
| 5 | Asymmetric Skewed | Latin American / post-Soviet patterns |
| 6 | Two-Party Symmetric Polarized | Stylised US two-party system |
| 7 | Two-Party Asymmetric Centrist Majority | Many European two-bloc systems |
| 8 | Two-Party Dominant Left | Dominant-party with formal primary process |
| 9 | Two-Party High Overlap | Low-polarization or catch-all party systems |
| 10 | Two-Party Diagonal Cross-Pressures | Coalitions split across economic and cultural axes |
| 11 | Factionalized Majority Party | Big-tent dominant parties with contested nominations |
| 12 | Three-Dimensional Primary Competition | Electorates split by economics, culture, and trust in institutions |
| 13 | Insurgent Outlier Candidate | Primary electorates with a highly energized insurgent wing |

## Installation

Install from PyPI:

```bash
pip install electoral-simulator
```

For local development:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
from electoral_sim.scenario import load_scenario
from electoral_sim.systems import get_all_systems
from electoral_sim.metrics import run_simulation

rng = np.random.default_rng(42)
config, electorate, candidates = load_scenario(
    "configs/scenarios/02_polarized_bimodal.yaml", rng=rng
)

systems = get_all_systems(rng=rng)
metrics = run_simulation(electorate, candidates, systems)

for m in sorted(metrics, key=lambda x: x.distance_to_median):
    print(f"{m.system_name:35s}  d_median={m.distance_to_median:.4f}"
          f"  majority_sat={m.majority_satisfaction:.3f}")
```

## Notebooks

The repository includes a growing notebook collection covering quickstarts,
social choice theory, and simulation-driven political questions. A guided index
is available in `notebooks/README.md`, including notebooks on topics like
Arrow's theorem, the median voter theorem in higher dimensions, strategic
voting, repeated-election polarization dynamics, primary dynamics, welfare
tradeoffs between majorities and minorities, and the distinction between
spatial representation and downstream policy consequences.


## CLI Runner

The package also ships with a lightweight command-line interface for running
scenarios without opening a notebook.

List the built-in system keys:

```bash
electoral-sim list-systems
```

List available scenario files:

```bash
electoral-sim list-scenarios
```

Run a scenario with the default suite of implemented systems:

```bash
electoral-sim run configs/scenarios/02_polarized_bimodal.yaml --seed 42
```

Run a smaller comparison with selected systems only:

```bash
electoral-sim run configs/scenarios/02_polarized_bimodal.yaml \
  --system plurality,score,irv \
  --seed 42 \
  --sort-by distance_to_median
```

Include the Fractional Ballot benchmark systems:

```bash
electoral-sim run configs/scenarios/02_polarized_bimodal.yaml \
  --include-fractional \
  --fractional-variant both \
  --fractional-sigmas 0.1,0.3,1.0
```

Machine-readable output is available in both JSON and CSV:

```bash
electoral-sim run configs/scenarios/02_polarized_bimodal.yaml \
  --system plurality,score \
  --format json
```

## Adding a New System

Subclass `ElectoralSystem` and implement a single `run` method:

```python
from electoral_sim.systems import ElectoralSystem
from electoral_sim.types import ElectionResult

class MySystem(ElectoralSystem):
    name = "My System"

    def run(self, ballots, candidates) -> ElectionResult:
        # ballots.plurality_votes, ballots.rankings, ballots.scores,
        # ballots.approvals, ballots.distances are all available
        winner_idx = ...
        return self._make_result(winner_idx, candidates)
```

## Adding a New Scenario

Create a YAML file in `configs/scenarios/`:

```yaml
name: "My Scenario"
real_world_analog: "Description"
n_voters: 5000
electorate:
  type: gaussian_mixture
  components:
    - weight: 0.6
      mean: [0.65, 0.55]
      std:  [0.10, 0.08]
    - weight: 0.4
      mean: [0.30, 0.40]
      std:  [0.10, 0.08]
candidates:
  - {label: "Candidate A", position: [0.70, 0.60]}
  - {label: "Candidate B", position: [0.50, 0.48]}
  - {label: "Candidate C", position: [0.25, 0.35]}
```

If you want to track demographic or coalition-level welfare, electorate
components can also carry optional `group` labels. Multiple components may
share the same label, which is useful when one group has internal ideological
variation:

```yaml
electorate:
  type: gaussian_mixture
  components:
    - weight: 0.30
      mean: [0.20, 0.40]
      cov: [[0.01, 0.00], [0.00, 0.01]]
      group: Group A
    - weight: 0.20
      mean: [0.40, 0.60]
      cov: [[0.01, 0.00], [0.00, 0.01]]
      group: Group A
    - weight: 0.50
      mean: [0.75, 0.50]
      cov: [[0.01, 0.00], [0.00, 0.01]]
      group: Group B
```

When no `group` labels are provided, scenarios behave exactly as before.


## Voting Strategies

Ballots can be generated under different voting strategies by passing a
strategy model to `run_simulation(...)`.

The currently available strategy models are:

| Strategy | Description |
|---|---|
| `SincereStrategy` | Ballots are derived directly from preference distances |
| `PluralityCompromiseStrategy` | Voters may abandon non-viable favourites under plurality |
| `ApprovalThresholdStrategy` | Voters approve candidates above a utility threshold |
| `ScoreMaxMinStrategy` | Voters exaggerate scores to a max-min scale |
| `RankedTruncationStrategy` | Voters submit only the top portion of a ranking |
| `RankedBuryingStrategy` | Voters demote a strong rival to the bottom of the ranking |
| `TurnoutStrategy` | Some voters abstain while participants vote sincerely |

If no strategy is specified, `run_simulation(...)` uses `SincereStrategy`.

Use a strategy explicitly in the Python API:

```python
import numpy as np
from electoral_sim.scenario import load_scenario
from electoral_sim.metrics import run_simulation
from electoral_sim.systems import Plurality
from electoral_sim.strategies import PluralityCompromiseStrategy

rng = np.random.default_rng(42)
config, electorate, candidates = load_scenario(
    "configs/scenarios/02_polarized_bimodal.yaml", rng=rng
)

metrics = run_simulation(
    electorate,
    candidates,
    systems=[Plurality()],
    strategy=PluralityCompromiseStrategy(
        compromise_rate=1.0,
        viability_threshold=0.15,
        frontrunner_count=2,
        rng=rng,
    ),
)
```

Other strategies are selected in the same way:

```python
from electoral_sim.metrics import run_simulation
from electoral_sim.strategies import (
    ApprovalThresholdStrategy,
    RankedTruncationStrategy,
    ScoreMaxMinStrategy,
    TurnoutStrategy,
)
from electoral_sim.systems import ApprovalVoting, InstantRunoff, ScoreVoting

approval_metrics = run_simulation(
    electorate,
    candidates,
    systems=[ApprovalVoting()],
    strategy=ApprovalThresholdStrategy(utility_threshold=0.65),
)

score_metrics = run_simulation(
    electorate,
    candidates,
    systems=[ScoreVoting()],
    strategy=ScoreMaxMinStrategy(utility_threshold=0.7),
)

ranked_metrics = run_simulation(
    electorate,
    candidates,
    systems=[InstantRunoff()],
    strategy=RankedTruncationStrategy(max_ranked=3),
)

turnout_metrics = run_simulation(
    electorate,
    candidates,
    systems=[ApprovalVoting()],
    strategy=TurnoutStrategy(turnout_probability=0.8),
)
```

To provide explicit polling information or other strategic context, pass a
`VotingContext` alongside the strategy:

```python
import numpy as np
from electoral_sim.metrics import run_simulation
from electoral_sim.strategies import PluralityCompromiseStrategy, VotingContext
from electoral_sim.systems import Plurality

context = VotingContext(
    poll_shares=np.array([0.42, 0.18, 0.40]),
)

metrics = run_simulation(
    electorate,
    candidates,
    systems=[Plurality()],
    strategy=PluralityCompromiseStrategy(),
    context=context,
)
```

## Liquid Democracy

Liquid democracy is available in the Python API through `DelegationProfile`,
`LiquidApprovalVoting`, and `LiquidScoreVoting`. Each participating voter has
one unit of voting power and either casts a ballot directly or delegates their
whole ballot to another voter. Delegation is transitive: if voter 0 delegates
to voter 1 and voter 1 delegates to voter 2, voter 2's ballot carries all three
units. Delegate choices are explicit; the model does not assume that delegates
are more informed or select delegates automatically.

```python
import numpy as np
from electoral_sim.ballots import BallotProfile
from electoral_sim.candidates import fixed_candidates
from electoral_sim.electorate import Electorate
from electoral_sim.liquid import (
    DelegationProfile, LiquidApprovalVoting, LiquidScoreVoting,
)
from electoral_sim.metrics import run_simulation

electorate = Electorate(np.array([[0.0], [0.1], [1.0]]))
candidates = fixed_candidates([[0.0], [1.0]], ["Left", "Right"])
ballots = BallotProfile.from_preferences(electorate, candidates, 0.2)

# Voter indices refer to ballot rows; -1 (or one's own index) means direct.
delegation = DelegationProfile([1, 2, -1])
resolution = delegation.resolve(ballots.active_voter_mask)
print(resolution.effective_weights)  # [0, 0, 3]

result = LiquidApprovalVoting(delegation).run(ballots, candidates)
print(result.winner_indices)  # [1]: voter 2 casts all represented power
print(result.metadata["approval_counts"])  # [0, 3]

# Existing metrics still evaluate the outcome against true voter preferences.
metrics = run_simulation(
    electorate, candidates,
    systems=[LiquidApprovalVoting(delegation), LiquidScoreVoting(delegation)],
    approval_threshold=0.2,
)
```

Delegation rules in this first implementation:

- **Cycles:** each cycle member casts their own fallback ballot. An incoming
  chain uses the ballot of the first cycle member it reaches. For `[1, 0, 1]`,
  the effective weights are `[1, 2, 0]`.
- **Abstention:** `active_voter_mask` determines participation, including
  participation by delegation. Inactive voters supply no power and cannot
  receive or forward it. An active voter's chain ending at an inactive voter
  is unrepresented. Keep delegators active; delegating is not abstaining.
- **Accounting:** represented plus unrepresented power equals the number of
  active voters. Rates and mean scores use represented power as the denominator.
  Elections with no represented power raise `ValueError`.
- **Ties:** the lowest candidate index wins, matching ordinary approval and
  score voting. With all voters voting directly, the corresponding tallies agree.
- **Diagnostics:** results include requested delegates, resolved destinations,
  effective weights, cycles, and participating/represented/unrepresented power
  in `metadata`. A destination of `-1` means no represented ballot.

Both rules use the final delegate's supplied approval or score ballot, including
any strategy applied when generating that ballot. They return the elected
candidate's actual position and work with `run_simulation` and group metrics.
A profile is tied to the electorate's voter ordering and must be rebuilt when
that ordering or its meaning changes. Liquid rules are opt-in and are not added
to the default system suite or CLI because they require a delegation profile.

## Spatial Reporting Models

The repository also includes practical reporting models for experiments where a
system does not observe voters' true spatial positions directly.

This is mainly useful for the fractional ballot benchmark, where one may want
to compare the truthful result with outcomes produced from noisy or strategic
reported positions.

The currently available reporting models are:

| Reporting model | Description |
|---|---|
| `HonestReporting` | Uses true voter positions unchanged |
| `GaussianNoiseReporting` | Adds symmetric random noise to reported positions |
| `BiasedNoiseReporting` | Applies a systematic shift to selected voters, optionally with noise |
| `DirectionalExaggerationReporting` | Moves selected voters away from or toward chosen candidates |
| `CoalitionMisreporting` | Pulls a selected bloc toward a shared false target position |

Selectors can be used to target only part of the electorate, for example with
`axis_threshold(...)`, `within_radius(...)`, `nearest_to_candidate(...)`, or
`candidate_supporters(...)`.

Use the reporting helpers in the Python API like this:

```python
import numpy as np
from electoral_sim.fractional import FractionalBallotDiscrete
from electoral_sim.fractional_reporting import run_fractional_reporting_simulation
from electoral_sim.reporting import BiasedNoiseReporting, GaussianNoiseReporting, axis_threshold

run = run_fractional_reporting_simulation(
    electorate,
    candidates,
    system=FractionalBallotDiscrete(sigma=0.3),
    reporting_model=GaussianNoiseReporting(noise_std=0.05, rng=np.random.default_rng(42)),
)

targeted_run = run_fractional_reporting_simulation(
    electorate,
    candidates,
    system=FractionalBallotDiscrete(sigma=0.3),
    reporting_model=BiasedNoiseReporting(
        bias=np.array([0.06, 0.0]),
        selector=axis_threshold(0, 0.45, side="le"),
    ),
)

print(run.truthful_result.winner_indices, run.reported_result.winner_indices)
print(run.robustness.outcome_shift, run.robustness.winner_changed)
```

## Repeated-Election Dynamics

The opt-in `electoral_sim.dynamics` package implements the geometric tools in
[*Geometric Comparisons of Electoral Rules Under Feedback*](https://arxiv.org/abs/2604.19985).
Use it to compare policy objectives on a given electorate or to run them over
repeated elections. It works with the existing electorate, candidate, ballot,
and policy objects.

### Compare coverage and next-round disagreement

Coverage minimizes the distance from an implemented policy to the voter
farthest from it. The disagreement oracle minimizes voter dispersion after
one projected, noiseless update. Both search the same finite menu and choose
the lexicographically first policy if scores tie.

```python
import numpy as np
from electoral_sim.candidates import fixed_candidates
from electoral_sim.dynamics import compare_policy_objectives, voter_step
from electoral_sim.electorate import Electorate

voters = Electorate(
    np.array([[0.0], [1.0]]),
    group_ids=np.array([0, 1]),
    group_names={0: "Left", 1: "Right"},
)
slate = fixed_candidates([[0.0], [0.5], [1.0]], ["Left", "Middle", "Right"])

def response(distance):
    return 0.2 + 0.2 * distance

comparison = compare_policy_objectives(voters, slate.positions, response)
for result in (comparison.coverage, comparison.disagreement):
    updated = voter_step(voters, result.policy, response)
    print(result.policy, result.radius, result.next_disagreement)
    print("Travel per voter:", np.abs(updated.preferences - voters.preferences).ravel())
```

Coverage selects the midpoint and moves both camps equally. The disagreement
oracle selects an endpoint and leaves less dispersion after the update.
Both endpoints achieve the same minimum, so the tie rule selects the left
endpoint and the right camp does all the moving. The comparison also exposes
every policy's two scores and the full set of minimizers for each objective.

### Run paired paths

This example compares sincere Plurality with the one-step disagreement oracle.
Each arm selects policies using its own current electorate. Both receive the
same additive shock for each voter and round. Omit the schedule for noiseless
updates.

```python
from electoral_sim.dynamics import (
    ballot_policy_selector, compare_trajectories, oracle_policy_selector,
)
from electoral_sim.systems import Plurality

rounds = 5
shocks = np.random.default_rng(42).normal(0.0, 0.01, (rounds, *voters.preferences.shape))
runs = compare_trajectories(
    voters, slate,
    ballot_policy_selector(Plurality()),
    oracle_policy_selector(slate.positions, "disagreement", response),
    response, rounds, voter_shocks=shocks,
)
for run in (runs.first, runs.second):
    print(run.final.disagreement, run.group_mean_travel)
    print([step.winner_radius for step in run.steps])
    print(run.final.group_dispersion.pairs)
```

Use `run_trajectory` for a single path. A ballot step records the winner
indices and the implemented policy separately, including when an electoral
system produces a collective policy. Set `freeze_first_policy=True` or
`freeze_second_policy=True` to keep that arm's initial implemented policy
for the full experiment. For moving platforms, supply a `candidate_response`
and a `support_rule` such as `nearest_support_weights` or a callable wrapping
`gaussian_support_weights` with a bandwidth. The candidate and voter updates
use the same pre-update state.

### Diagnostics and bounds

| Tool | Use |
|---|---|
| `winner_radius`, `dispersion`, `supporter_centroid_radius` | Measure policy coverage, voter or platform dispersion, and platform distance from supporter targets |
| `decompose_group_dispersion`, `cumulative_voter_travel` | Split dispersion into within- and between-group components, report raw and weighted centroid gaps for each pair, and sum individual movement over time |
| `voter_step`, `candidate_step`, `supporter_centroids` | Apply distance feedback in a box, with an optional common voter anchor, slate mean reversion, or additive shocks |
| `occupied_distance_factor`, `winner_radius_factor`, `expected_dispersion_bound` | Compute one-step factors and a conditional expected dispersion bound. The winner-radius formula assumes winner-only attraction |
| `finite_horizon_disagreement_bound`, `noiseless_pathwise_bound` | Use a uniform contraction factor for a finite-horizon expectation bound, or multiply the realized factors along a noiseless path |
| `candidate_dispersion_factor`, `gaussian_alignment_bound`, `local_target_alignment` | Analyze candidate movement using an alignment bound between platforms and supporter targets |
| `grid_objective_error_bounds` | Bound the discretization error in winner radius and the square root of forecast dispersion from a known grid covering radius |

Dispersion is mean squared Euclidean distance to the population centroid.
The expectation bounds assume conditionally mean-zero additive shocks.
Supply an upper bound on their average conditional squared **Euclidean
norm** across voters. The finite-horizon expectation bound uses a factor
below one that holds uniformly over possible states. For a noiseless path
you can use the occupied-distance factors at each realized state.

The [dynamics tutorial](notebooks/electoral_dynamics_paper_tutorial.ipynb)
walks through the oracle comparison, shared-shock trajectories, and bounds.
The [paper's replication bundle](https://github.com/mukhes3/eletoral_dynamics/tree/code-v44)
contains the frozen configurations, data, and scripts used for the paper.

## Group Welfare Metrics

Electorates can optionally carry per-voter group labels, which makes it
possible to evaluate how different electoral systems affect different groups
through the same welfare lens used elsewhere in the package.

This support is backward compatible:

- if no group labels are present, the rest of the simulator works exactly as before
- existing overall metrics such as `distance_to_median` and `mean_voter_distance` are unchanged
- group-aware analysis is available only when you opt into labeled electorates

Use `compute_group_metrics(...)` on an election result to get per-group mean
distance to the outcome, worst-case distance, majority satisfaction, population
share, welfare, and simple disparity summaries:

```python
from electoral_sim.ballots import BallotProfile
from electoral_sim.metrics import compute_group_metrics
from electoral_sim.systems import Plurality

ballots = BallotProfile.from_preferences(electorate, candidates)
result = Plurality().run(ballots, candidates)
group_summary = compute_group_metrics(result, electorate, candidates)

for group in group_summary.groups:
    print(
        group.group_name,
        group.population_share,
        group.mean_voter_distance,
        group.majority_satisfaction,
    )

print(group_summary.max_mean_distance_gap)
print(group_summary.min_group_welfare)
```

## Running Tests

```bash
pytest tests/ -v
```

## Project Structure

```
electoral_sim/
├── cli.py          # Command-line runner
├── strategies/     # Sincere and strategic ballot-generation models
├── reporting/      # Honest, noisy, and adversarial spatial reporting models
├── electorate/     # Voter distribution generation (Gaussian, GMM, uniform)
├── candidates/     # Candidate positioning in [0,1]^N
├── ballots/        # BallotProfile: all ballot types from preference vectors
├── systems/        # Electoral system implementations, including PR variants
├── fractional.py   # Fractional Ballot (hypothetical benchmark)
├── fractional_reporting.py  # Helpers for reported-position fractional experiments
├── dynamics/       # Geometry, distance feedback, policy oracles, and repeated elections
├── metrics/        # Distance metrics, Monte Carlo runner
├── primaries/      # Two-party primary pipeline
├── scenario.py     # YAML scenario loader
├── utils/          # Visualization helpers
└── types.py        # ElectionResult dataclass
configs/
└── scenarios/      # Built-in scenario definitions
notebooks/
tests/              # Unit tests for simulator, visualization, and CLI behaviour
```

## Companion repo

If you want a more user-friendly way to create scenarios, check out the companion repo [electoral_scenario_studio](https://github.com/mukhes3/electoral_scenario_studio) for natural-language authoring, iterative refinement, and visual scenario editing before running comparisons in `electoral_sim`.

## Citation

If you use this package in your research, please cite:
```bibtex
@misc{mukherjee2026electoralsystemssimulatoropen,
      title={Electoral Systems Simulator: An Open Framework for Comparing Electoral Mechanisms Across Voter Distribution Scenarios}, 
      author={Sumit Mukherjee},
      year={2026},
      eprint={2603.08752},
      archivePrefix={arXiv},
      primaryClass={cs.GT},
      url={https://arxiv.org/abs/2603.08752}, 
}

@misc{mukherjee2026geometriccomparisonselectoralrules,
      title={Geometric Comparisons of Electoral Rules Under Feedback}, 
      author={Sumit Mukherjee},
      year={2026},
      eprint={2604.19985},
      archivePrefix={arXiv},
      primaryClass={cs.GT},
      url={https://arxiv.org/abs/2604.19985}, 
}
```
