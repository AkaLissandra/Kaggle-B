"""Read-only audit of the completed reward-dispatch experiment; no rollouts."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SOURCE = Path('C:/Users/tuanl/.codex/worktrees/reward-dispatch/Kaggle-B')
sys.path.insert(0, str(SOURCE))
sys.path.insert(1, str(SOURCE / 'starter-kit'))
from research_lab import project, rounds
from research.policies.reward_dispatch import RewardDispatchPolicy
import numpy as np
import pandas as pd
from smart_buildings.smart_control.reward.electricity_energy_cost import ElectricityEnergyCost
from smart_buildings.smart_control.reward.natural_gas_energy_cost import NaturalGasEnergyCost, GAS_PRICE_BY_MONTH_SOURCE

round_id = 'round-011-reward-dispatch'
m = rounds.load_round(round_id)
rounds._design(m)
rounds._check_runtime_inputs(m, m['stages']['development'])
assert project.environment() == m['stages']['development']['environment']
assert m['stages']['smoke']['environment'] == m['stages']['development']['environment']
data = rounds.collect(m, 'development', ['control', 'reward-dispatch'])
episodes = []
for name, cases in data.items():
    for case, r in cases.items():
        guarded = {k: v for k, v in r['policy_diagnostics'].items() if 'guarded' in k}
        assert all(v == 0 for v in guarded.values()), (name, case, guarded)
        assert r['configured_steps'] == r['total_steps'] == 8640
        episodes.append(dict(policy=name, scenario=case, steps=r['total_steps'],
                             action_steps_checked=r['action_steps_checked'], guarded_fields=guarded))
comparison = rounds.compare(round_id, 'development', candidate='reward-dispatch')
root = SOURCE / 'research/rounds' / round_id
saved = json.loads((root / 'decision.json').read_text(encoding='utf-8'))
assert comparison == saved['scores']['development']

# Match the documented median-gas approximation, using public cost APIs.
median = float(np.median(GAS_PRICE_BY_MONTH_SOURCE))
assert median == 7.225
electric = ElectricityEnergyCost()
gas = NaturalGasEnergyCost(gas_price_by_month=[median] * 12)
coefficient_checks = 0
max_error = 0.0
for ahus in (1, 2, 3, 4):
    weights = RewardDispatchPolicy._reward_power_weights(ahus)
    for daytype, date in ((0, '2023-01-08'), (1, '2023-01-10')):
        for hour in range(24):
            start = pd.Timestamp(date, tz='UTC') + pd.Timedelta(hours=hour)
            end = start + pd.Timedelta(seconds=300)
            er = electric.cost(start, end, 80000 * ahus) + gas.cost(start, end, 205000 * ahus)
            cr = electric.carbon(start, end, 80000 * ahus) + gas.carbon(start, end, 205000 * ahus)
            expected = np.array([
                .2 * electric.cost(start, end, 1) / er + .2 * electric.carbon(start, end, 1) / cr,
                .2 * gas.cost(start, end, 1) / er + .2 * gas.carbon(start, end, 1) / cr,
            ])
            actual = weights[daytype, hour]
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
            coefficient_checks += 1

evidence = {
    'reviewed_at_utc': datetime.now(timezone.utc).isoformat(),
    'source_worktree': str(SOURCE), 'round': round_id,
    'verification': {
        'design_hash': 'passed', 'simulator_adapter_policy_scenario_hashes': 'passed',
        'environment_matches_current': 'passed', 'smoke_development_environment_equal': 'passed',
        'raw_run_keys_exact_coverage_full_steps_actions': 'passed', 'guarded_fallbacks': 'zero',
        'recomputed_comparison_equals_recorded_decision': True,
        'power_coefficient_combinations_checked_against_public_cost_apis': coefficient_checks,
        'power_coefficient_max_absolute_error': max_error,
        'gas_price_check_scope': 'Published median approximation; not all actual monthly tariffs.',
        'fresh_rollouts': False,
    },
    'episodes': episodes, 'comparison': comparison,
    'input_json_sha256': {str(p.relative_to(SOURCE)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(root.rglob('*.json'))},
}
out = Path(__file__).parent / 'verification.json'
out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'verification': evidence['verification'], 'output': str(out)}, indent=2))
