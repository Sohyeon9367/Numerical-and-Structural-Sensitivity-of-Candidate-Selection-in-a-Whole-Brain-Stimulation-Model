"""Independent numerical verification of saved-score benchmark outputs."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_D7 = REPO_ROOT / 'data' / 'D7_benchmark_evaluation'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DEFAULT_D7)
    p.add_argument('--results', type=Path, default=DEFAULT_D7 / 'results')
    a = p.parse_args()

    checks = []
    def check(name, ok):
        checks.append({'check': name, 'pass': bool(ok)})

    read = lambda name: pd.read_csv(a.data_dir / name)
    saved = read('locked_policy_evaluation.csv')
    saved = saved[(saved.endpoint == 'spectral') & saved.policy.isin(['Fast1', 'Fast2', 'Fast4', 'Top2Ref1', 'Top2Ref2', 'Ref2', 'Ref4'])]
    new = pd.read_csv(a.results / 'all_policy_choices_costs.csv')
    m = saved.merge(new, on=['person', 'group', 'policy'], validate='one_to_one', suffixes=('_saved', '_new'))
    check('All 168 original candidate choices reproduced', len(m) == 168 and (m.selected == m.candidate).all())
    check('All original heldout scores reproduced', np.allclose(m.heldout_score_saved, m.heldout_score_new, atol=1e-15, rtol=0))

    costs = read('spectral_decision_costs.csv').merge(new, on=['person', 'group', 'policy'], validate='one_to_one')
    check('All original decision costs reproduced', np.allclose(costs.decision_worker_s / 60, costs.decision_worker_min, atol=1e-12, rtol=0))

    prim = read('planned_contrasts_by_individual.csv')
    prim = prim[(prim.endpoint == 'spectral') & (prim.contrast == 'refinement_minus_fast2')]
    pairs = pd.read_csv(a.results / 'selection_paths_by_case.csv')
    pair = pairs[pairs.paths == '0,1']
    j = prim.merge(pair, on=['person', 'group'], validate='one_to_one', suffixes=('_saved', '_new'))
    check('Original primary pair contrasts unchanged', len(j) == 24 and np.allclose(j.difference_saved, j.difference_new, atol=1e-15, rtol=0))
    check('All six path combinations have every case once', len(pairs) == 144 and not pairs.duplicated(['paths', 'person']).any() and (pairs.groupby('paths').size() == 24).all())

    cross = pd.read_csv(a.results / 'measurement_cross_evaluation_by_case.csv')
    diagonal = cross[cross.selection_definition == cross.evaluation_definition]
    allprim = read('planned_contrasts_by_individual.csv')
    j = diagonal.merge(allprim, left_on=['person', 'group', 'selection_definition', 'contrast'], right_on=['person', 'group', 'endpoint', 'contrast'], validate='one_to_one', suffixes=('_new', '_saved'))
    check('Every existing measurement contrast reproduced on diagonal', len(j) == 192 and np.allclose(j.difference_new, j.difference_saved, atol=1e-15, rtol=0))

    scores = read('per_task_scores.csv')
    scores = scores[(scores.kind != 'sham') & (scores.endpoint == 'spectral')]
    check('Independent selection and evaluation IDs remain disjoint', set(scores[scores.phase == 'selection'].rep).isdisjoint(set(scores[scores.phase == 'evaluation'].rep)))

    cov = pd.read_csv(a.results / 'candidate_preservation_by_case.csv')
    cov = cov[cov.endpoint == 'spectral'].set_index('person')
    independent = []
    for person, v in scores.groupby('person'):
        candidates = sorted(v.protocol.unique())
        arrays = []
        for dt in [0.5, 0.25]:
            mat = v[(v.dt_ms == dt) & v.rep.isin([0, 1])].pivot(index='protocol', columns='rep', values='score').loc[candidates, [0, 1]].to_numpy()
            order = np.argsort(-mat.mean(axis=1), kind='stable')
            arrays.append([candidates[i] for i in order])
        f, r = arrays
        independent.append(bool(cov.loc[person, 'reference_best_included']) == (r[0] in f[:2]) and abs(cov.loc[person, 'top2_recall'] - len(set(f[:2]) & set(r[:2])) / 2) < 1e-15)
    check('Candidate coverage independently reconstructed with arrays', all(independent) and len(independent) == 24)

    job = read('production_job_times.csv')
    fast3 = job[(job.dt_ms == 0.5) & (job.phase == 'selection') & job.rep.isin([0, 1, 2])].copy()
    fast3['person'] = fast3.group + ':' + fast3['index'].astype(str)
    sums = fast3.groupby('person').wall_s.sum() / 60
    reported = new[new.policy == 'Fast3'].set_index('person').decision_worker_min
    check('Fast3 uses exactly three full 15-input jobs per case', (fast3.n_candidates == 15).all() and (fast3.groupby('person').size() == 3).all() and np.allclose(sums.loc[reported.index], reported, atol=1e-12, rtol=0))

    report = {'passed': sum(c['pass'] for c in checks), 'total': len(checks), 'checks': checks, 'new_simulations': False}
    (a.results / 'INDEPENDENT_RECONSTRUCTION_CHECK.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert report['passed'] == report['total'], [c for c in checks if not c['pass']]
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
