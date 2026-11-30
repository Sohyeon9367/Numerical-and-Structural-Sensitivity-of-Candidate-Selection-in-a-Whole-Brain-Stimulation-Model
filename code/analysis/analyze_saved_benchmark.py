"""Reusable saved-score benchmark analyses, without new simulation.

Run directly from the repository root with default paths:
    python code/analysis/analyze_saved_benchmark.py

Or supply explicit CSV paths via --scores, --jobs, --costs, and --out.
Selection uses only selection-bank scores; evaluation uses the independent evaluation bank.
All added intervals are descriptive pointwise conditional stratified bootstraps.
"""
from pathlib import Path
import argparse, hashlib, io, itertools, json, platform
import numpy as np
import pandas as pd

SEED = 2026111191
DRAWS = 10000
ENDPOINTS = ['spectral', 'common50_global', 'common50_normalized_mean', 'common50_mean_log']
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_D7 = REPO_ROOT / 'data' / 'D7_benchmark_evaluation'


def write_json(path, obj):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=convert, allow_nan=False), encoding='utf-8')


def bootstrap(values, groups):
    values = np.asarray(values, float)
    groups = np.asarray(groups)
    assert len(values) == len(groups) and np.isfinite(values).all()
    order = [g for g in ['HC', 'MCI', 'mild_AD', 'moderate_AD'] if g in groups]
    order += sorted(set(groups) - set(order))
    rng = np.random.default_rng(SEED)
    ix = np.concatenate([rng.choice(np.flatnonzero(groups == g), (DRAWS, sum(groups == g)), replace=True) for g in order], axis=1)
    means = values[ix].mean(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        'mean': float(values.mean()), 'CI95_low': float(lo), 'CI95_high': float(hi),
        'n': len(values), 'SD': float(values.std(ddof=1)), 'median': float(np.median(values)),
        'n_negative': int(sum(values < 0)), 'n_zero': int(sum(values == 0)), 'n_positive': int(sum(values > 0)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=DEFAULT_D7)
    ap.add_argument('--scores', type=Path)
    ap.add_argument('--jobs', type=Path)
    ap.add_argument('--costs', type=Path)
    ap.add_argument('--out', type=Path, default=DEFAULT_D7 / 'results')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    paths = {
        'scores': args.scores or (args.data_dir / 'per_task_scores.csv'),
        'jobs':   args.jobs   or (args.data_dir / 'production_job_times.csv'),
        'costs':  args.costs  or (args.data_dir / 'spectral_decision_costs.csv'),
    }
    raw = {k: p.read_bytes() for k, p in paths.items()}
    source_info = {
        'input_files': {k: p.name for k, p in paths.items()},
        'input_sha256': {k: hashlib.sha256(b).hexdigest() for k, b in raw.items()},
    }
    frames = {k: pd.read_csv(io.BytesIO(b)) for k, b in raw.items()}
    scores, jobs, costs = frames['scores'], frames['jobs'], frames['costs']
    assert not scores.duplicated(['person', 'protocol', 'endpoint', 'dt_ms', 'rep']).any()
    assert np.isfinite(scores.score).all()
    scores = scores[scores.kind != 'sham'].copy()
    selection_reps = sorted(scores.loc[scores.phase == 'selection', 'rep'].unique())
    evaluation_reps = sorted(scores.loc[scores.phase == 'evaluation', 'rep'].unique())
    assert selection_reps == [0, 1, 2, 3] and set(selection_reps).isdisjoint(evaluation_reps)
    assert len(evaluation_reps) == 8

    people = sorted(scores.person.unique())
    mats = {}
    person_group = {}
    for (person, endpoint), a in scores.groupby(['person', 'endpoint'], sort=True):
        candidates = sorted(a.protocol.unique())
        person_group[person] = a.group.iloc[0]
        fast = a[(a.dt_ms == 0.5) & a.rep.isin(selection_reps)].pivot(index='protocol', columns='rep', values='score').reindex(candidates)
        ref  = a[(a.dt_ms == 0.25) & a.rep.isin(selection_reps)].pivot(index='protocol', columns='rep', values='score').reindex(candidates)
        test = a[(a.dt_ms == 0.25) & a.rep.isin(evaluation_reps)].pivot(index='protocol', columns='rep', values='score').reindex(candidates)
        assert fast.shape == ref.shape == (len(candidates), 4) and test.shape == (len(candidates), 8)
        assert all(not m.isna().any().any() for m in [fast, ref, test])
        mats[person, endpoint] = (fast, ref, test)

    def rank(v):
        return list(v.sort_index().sort_values(ascending=False, kind='stable').index)

    def select(person, endpoint, reps):
        f, r, _ = mats[person, endpoint]
        short = rank(f.loc[:, list(reps)].mean(axis=1))[:2]
        refined = rank(r.loc[short, list(reps)].mean(axis=1))[0]
        return short[0], refined, short

    coverage = []
    for person in people:
        for endpoint in ['spectral', 'locking_10', 'locking_40']:
            f, r, _ = mats[person, endpoint]
            fast2 = rank(f[[0, 1]].mean(axis=1))[:2]
            ref_order = rank(r[[0, 1]].mean(axis=1))
            means = r[[0, 1]].mean(axis=1)
            coverage.append({
                'person': person, 'group': person_group[person], 'endpoint': endpoint,
                'fast_top2': json.dumps(fast2), 'reference_top2': json.dumps(ref_order[:2]),
                'reference_best_included': ref_order[0] in fast2,
                'both_reference_top2_included': set(ref_order[:2]) == set(fast2),
                'top2_recall': len(set(ref_order[:2]) & set(fast2)) / 2,
                'selection_reference_shortlist_regret': float(means.max() - means.loc[fast2].max()),
            })
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(args.out / 'candidate_preservation_by_case.csv', index=False)
    cov_summary = []
    for endpoint, a in coverage.groupby('endpoint', sort=False):
        cov_summary.append({
            'endpoint': endpoint, 'n': len(a),
            'reference_best_included': int(a.reference_best_included.sum()),
            'both_reference_top2_included': int(a.both_reference_top2_included.sum()),
            'mean_top2_recall': float(a.top2_recall.mean()),
            'mean_shortlist_regret': float(a.selection_reference_shortlist_regret.mean()),
            'max_shortlist_regret': float(a.selection_reference_shortlist_regret.max()),
        })
    pd.DataFrame(cov_summary).to_csv(args.out / 'candidate_preservation_summary.csv', index=False)

    path_rows = []
    for pair in itertools.combinations(selection_reps, 2):
        for person in people:
            fast, refined, short = select(person, 'spectral', pair)
            test = mats[person, 'spectral'][2]
            diff = test.loc[refined].to_numpy() - test.loc[fast].to_numpy()
            path_rows.append({
                'paths': ','.join(map(str, pair)), 'person': person, 'group': person_group[person],
                'Fast2_candidate': fast, 'Top2Ref2_candidate': refined, 'shortlist': json.dumps(short),
                'different_choices': fast != refined, 'difference': float(diff.mean()),
                'path_differences': json.dumps(diff.tolist()),
            })
    path_rows = pd.DataFrame(path_rows)
    path_rows.to_csv(args.out / 'selection_paths_by_case.csv', index=False)
    path_summary = []
    for pair, a in path_rows.groupby('paths', sort=True):
        path_summary.append({
            'paths': pair, 'original_primary_pair': pair == '0,1',
            'different_choices': int(a.different_choices.sum()), **bootstrap(a.difference, a.group),
        })
    pd.DataFrame(path_summary).to_csv(args.out / 'selection_paths_summary.csv', index=False)

    locked, newcost = [], []
    for person in people:
        group = person_group[person]
        f, r, t = mats[person, 'spectral']
        selection = {}
        for k in [1, 2, 3, 4]:
            selection[f'Fast{k}'] = rank(f.iloc[:, :k].mean(axis=1))[0]
        for k in [1, 2]:
            selection[f'Top2Ref{k}'] = select(person, 'spectral', list(range(k)))[1]
        for k in [2, 4]:
            selection[f'Ref{k}'] = rank(r.iloc[:, :k].mean(axis=1))[0]
        index = int(scores.loc[scores.person == person, 'index'].iloc[0])
        task_times = jobs[(jobs.group == group) & (jobs['index'] == index) & (jobs.dt_ms == 0.5) & (jobs.phase == 'selection') & jobs.rep.isin([0, 1, 2])]
        assert len(task_times) == 3 and (task_times.n_candidates == 15).all()
        fast3_cost = float(task_times.wall_s.sum()) / 60
        for policy, candidate in selection.items():
            if policy == 'Fast3':
                cost = fast3_cost
            else:
                c = costs[(costs.person == person) & (costs.policy == policy)]
                assert len(c) == 1
                cost = float(c.decision_worker_s.iloc[0]) / 60
            ev = t.loc[candidate].to_numpy()
            diff = ev - t.loc[selection['Fast2']].to_numpy()
            locked.append({
                'person': person, 'group': group, 'policy': policy, 'candidate': candidate,
                'heldout_score': float(ev.mean()), 'gain_vs_Fast2': float(diff.mean()),
                'different_choice_vs_Fast2': candidate != selection['Fast2'],
                'decision_worker_min': cost,
                'evaluation_bank_regret': float(t.mean(axis=1).max() - ev.mean()),
                'evaluation_scores': json.dumps(ev.tolist()),
            })
        ref3 = t.loc[selection['Top2Ref2']].to_numpy() - t.loc[selection['Fast3']].to_numpy()
        newcost.append({
            'person': person, 'group': group,
            'Top2Ref2_candidate': selection['Top2Ref2'], 'Fast3_candidate': selection['Fast3'],
            'different_choices': selection['Top2Ref2'] != selection['Fast3'],
            'difference': float(ref3.mean()), 'path_differences': json.dumps(ref3.tolist()),
        })
    locked = pd.DataFrame(locked)
    locked.to_csv(args.out / 'all_policy_choices_costs.csv', index=False)
    policy_summary = []
    for policy, a in locked.groupby('policy', sort=False):
        score = bootstrap(a.heldout_score, a.group)
        gain = bootstrap(a.gain_vs_Fast2, a.group)
        policy_summary.append({
            'policy': policy, 'n': len(a),
            'mean_decision_worker_min': float(a.decision_worker_min.mean()),
            'mean_score': score['mean'], 'score_CI95_low': score['CI95_low'], 'score_CI95_high': score['CI95_high'],
            'mean_gain_vs_Fast2': gain['mean'], 'gain_CI95_low': gain['CI95_low'], 'gain_CI95_high': gain['CI95_high'],
            'different_choices_vs_Fast2': int(a.different_choice_vs_Fast2.sum()),
            'mean_finite_bank_regret': float(a.evaluation_bank_regret.mean()),
        })
    pd.DataFrame(policy_summary).to_csv(args.out / 'cost_performance.csv', index=False)
    newcost = pd.DataFrame(newcost)
    newcost.to_csv(args.out / 'Top2Ref2_minus_Fast3_by_case.csv', index=False)
    near = bootstrap(newcost.difference, newcost.group)
    near['different_choices'] = int(newcost.different_choices.sum())
    costs_mean = locked.groupby('policy').decision_worker_min.mean()
    near.update({
        'Fast3_worker_min': float(costs_mean.Fast3),
        'Top2Ref2_worker_min': float(costs_mean.Top2Ref2),
        'Ref2_worker_min': float(costs_mean.Ref2),
        'Top2Ref2_cost_increment_vs_Fast3_percent': float(100 * (costs_mean.Top2Ref2 / costs_mean.Fast3 - 1)),
        'Top2Ref2_saving_vs_Ref2_percent': float(100 * (1 - costs_mean.Top2Ref2 / costs_mean.Ref2)),
    })
    write_json(args.out / 'near_cost_summary.json', near)

    cross = []
    for selection_definition in ENDPOINTS:
        for person in people:
            fast, refined, _ = select(person, selection_definition, [0, 1])
            f = mats[person, selection_definition][0]
            selected = {'Fast2': fast, 'Top2Ref2': refined, 'Fast4': rank(f.mean(axis=1))[0]}
            for evaluation_definition in ENDPOINTS:
                test = mats[person, evaluation_definition][2]
                for name, left, right in [('refinement_minus_fast2', 'Top2Ref2', 'Fast2'), ('fast4_minus_refinement', 'Fast4', 'Top2Ref2')]:
                    delta = test.loc[selected[left]].to_numpy() - test.loc[selected[right]].to_numpy()
                    cross.append({
                        'selection_definition': selection_definition, 'evaluation_definition': evaluation_definition,
                        'contrast': name, 'person': person, 'group': person_group[person],
                        'left': selected[left], 'right': selected[right],
                        'different_choices': selected[left] != selected[right], 'difference': float(delta.mean()),
                    })
    cross = pd.DataFrame(cross)
    cross.to_csv(args.out / 'measurement_cross_evaluation_by_case.csv', index=False)
    cross_summary = []
    for key, a in cross.groupby(['selection_definition', 'evaluation_definition', 'contrast'], sort=True):
        cross_summary.append(dict(zip(['selection_definition', 'evaluation_definition', 'contrast'], key)) | {
            'different_choices': int(a.different_choices.sum()), **bootstrap(a.difference, a.group),
        })
    pd.DataFrame(cross_summary).to_csv(args.out / 'measurement_cross_evaluation_summary.csv', index=False)

    diagnostics = []
    for name, a in [('Fast3 contrast', newcost)] + [(f'paths {pair}', a) for pair, a in path_rows.groupby('paths')]:
        v = a.difference.to_numpy()
        q1, q3 = np.quantile(v, [0.25, 0.75])
        iqr = q3 - q1
        diagnostics.append({
            'analysis': name, 'n': len(v), 'finite': bool(np.isfinite(v).all()),
            'zeros': int(sum(v == 0)), 'min': float(v.min()), 'max': float(v.max()), 'IQR': float(iqr),
            'outside_1_5_IQR_descriptive': int(sum((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr))),
            'excluded': 0,
            'assumptions': 'Paired case means; within-setting resampling; discrete finite sample conditional on the saved model and selection/evaluation banks. No normality assumption; no outlier removal. Path pairs overlap and are not independent replications.',
        })
    write_json(args.out / 'DESIGN_AND_DIAGNOSTICS.json', diagnostics)
    summary = {
        'scope': 'Saved-score benchmark analyses; no new simulations and no replacement of the two original primary contrasts.',
        'n_people': len(people), 'selection_paths': selection_reps, 'evaluation_paths': evaluation_reps,
        'bootstrap_seed': SEED, 'bootstrap_draws': DRAWS,
        'interval_scope': 'Pointwise 95%, conditional on fixed candidate choices and saved banks; not multiplicity-adjusted across added analyses.',
        'zero_or_negative_pair_means': int(sum(p['mean'] <= 0 for p in path_summary)),
        'versions': {'Python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
        **source_info,
    }
    write_json(args.out / 'ANALYSIS_SUMMARY.json', summary)
    print(json.dumps({
        'candidate_preservation': cov_summary,
        'selection_paths': path_summary,
        'near_cost': near,
        'common_original_evaluation': [r for r in cross_summary if r['evaluation_definition'] == 'spectral' and r['contrast'] == 'refinement_minus_fast2'],
    }, indent=2))


if __name__ == '__main__':
    main()
