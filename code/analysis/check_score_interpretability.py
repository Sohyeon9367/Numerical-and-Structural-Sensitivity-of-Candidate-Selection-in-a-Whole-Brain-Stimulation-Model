"""Exploratory post hoc check of fixed clinical scores and saved predictions.

No reference search, outcome-based optimization, model refitting, altered cohort,
or replacement of any established result is performed.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parents[1]
O=H/'analysis/score_interpretability';O.mkdir(exist_ok=True)
REF=-1.3773487643001447
SEED=20261109
sources=[H/'Reproducibility/multicenter_results/participant_table.csv',
         H/'analysis/AD_OOF_predictions.csv', H/'analysis/AD_LOCO_predictions.csv',
         H/'Reproducibility/multicenter_results/OOF_predictions.csv',
         H/'Reproducibility/multicenter_results/LOCO_predictions.csv',
         H/'Reproducibility/analyze_development.py',
         H/'Reproducibility/analyze_multicenter.py',
         H/'Reproducibility/RESULT_FILE_INDEX.csv']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
hashes={str(p.relative_to(H)):sha(p) for p in sources}
plan={'status':'exploratory and post hoc; requested after established results were inspected',
      'question':'Does the fixed-reference fold change the clinical score beyond the monotonic ratio, and do saved predictions distinguish them?',
      'reference':REF,'reference_fitting':False,'cohort_changes':False,'new_model_fitting':False,
      'scopes':['all released EEG-marker participants by archive diagnostic label','unchanged complete-case participants with diagnostic agreement'],
      'descriptives':['strict counts below/equal/above fixed reference','Pearson and tied-rank Spearman score correlation','departure from exact upper-branch affine identity','branch-specific score range'],
      'prediction_contrast':'paired squared error of saved g predictions minus saved negative-log-ratio predictions',
      'uncertainty':'2000 participant bootstrap resamples of the fixed paired predictions, same seed as existing procedure; conditional on realized fits; not refitted/cluster-bootstrap/external validation',
      'formal_equivalence_test':False,'p_values_added':False,'seed':SEED,'source_sha256':hashes}
(O/'analysis_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
d=pd.read_csv(sources[0]);assert d.participant_id.is_unique
assert len(d)==764 and int(d.complete_case.sum())==654
d['x']=-d.negative_log_theta_alpha
d['g_recomputed']=-abs(d.x-REF)
d['branch']=np.select([d.x<REF,d.x>REF],['below','above'],default='equal')
d['upper_branch_affine_departure']=d.g_recomputed-(d.negative_log_theta_alpha+REF)
assert np.max(abs(d.original_g-d.g_recomputed))<1e-12
assert np.allclose(d.x,np.log(d['PSD/thetan/mean']/d['PSD/alphan/mean']),atol=1e-12)
groups=[]
for scope,q in [('All EEG-marker participants',d),('Complete-case participants',d[d.complete_case])]:
    for group,z in q.groupby('diagnostic'):
        m=z.negative_log_theta_alpha;g=z.g_recomputed
        r=float(g.corr(m));rho=float(g.rank(method='average').corr(m.rank(method='average')))
        n=len(z)
        row={'scope':scope,'diagnosis':group,'n':n,'below':int((z.x<REF).sum()),'equal':int((z.x==REF).sum()),'above':int((z.x>REF).sum()),'x_min':float(z.x.min()),'x_max':float(z.x.max()),'pearson_r':r,'spearman_rho':rho,'one_minus_pearson':max(0.,1-r),'one_minus_spearman':max(0.,1-rho),'max_absolute_affine_departure':float(abs(z.upper_branch_affine_departure).max()),'g_mean':float(g.mean()),'g_SD':float(g.std(ddof=1)),'m_mean':float(m.mean()),'m_SD':float(m.std(ddof=1))}
        for branch in ['below','equal','above']:row[branch+'_percent']=100*row[branch]/n
        assert row['below']+row['equal']+row['above']==n
        groups.append(row)
pd.DataFrame(groups).to_csv(O/'branch_counts_and_score_relations.csv',index=False)
d[['participant_id','diagnostic','complete_case','x','negative_log_theta_alpha','g_recomputed','branch','upper_branch_affine_departure']].to_csv(O/'participant_score_check.csv',index=False)
contrasts=[]
for population,scheme,path in [('AD','Participant',sources[1]),('AD','Center',sources[2]),('AD+MCI','Participant',sources[3]),('AD+MCI','Center',sources[4])]:
    v=pd.read_csv(path)
    a=v[v.model=='original_g'].sort_values('participant_id').reset_index(drop=True)
    b=v[v.model=='monotonic'].sort_values('participant_id').reset_index(drop=True)
    assert a.participant_id.equals(b.participant_id)
    assert a.fold.equals(b.fold) and a.center.equals(b.center) and a.observed.equals(b.observed)
    assert a.participant_id.is_unique
    n=len(a);assert n==(201 if population=='AD' else 348)
    y=a.observed.to_numpy();p=a.prediction.to_numpy();q=b.prediction.to_numpy()
    delta=(p-y)**2-(q-y)**2
    ix=np.random.default_rng(SEED).integers(0,n,(2000,n))
    lo,hi=np.quantile(delta[ix].mean(1),[.025,.975])
    row={'population':population,'holdout':scheme,'n':n,'g_RMSE':float(np.sqrt(np.mean((p-y)**2))),'monotonic_RMSE':float(np.sqrt(np.mean((q-y)**2))),'g_minus_monotonic_MSE':float(delta.mean()),'conditional_ci_low':float(lo),'conditional_ci_high':float(hi),'prediction_RMS_difference':float(np.sqrt(np.mean((p-q)**2))),'prediction_max_absolute_difference':float(abs(p-q).max()),'conditional_interval_includes_zero':bool(lo<=0<=hi)}
    contrasts.append(row)
pd.DataFrame(contrasts).to_csv(O/'paired_saved_prediction_contrasts.csv',index=False)
for p in sources:assert sha(p)==hashes[str(p.relative_to(H))]
summary={'status':'completed','reference_unchanged':REF,'source_files_unchanged':hashes,'n_marker_participants':len(d),'n_complete_cases':int(d.complete_case.sum()),'n_below_reference':int((d.x<REF).sum()),'stored_g_max_reconstruction_error':float(abs(d.original_g-d.g_recomputed).max()),'no_new_fits':True,'no_new_stimulation_simulations':True,'no_reference_optimization':True,'existing_results_overwritten':False,'versions':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__},'interpretation':'Exactly an affine shift for groups entirely above h; highly redundant but not identical in AD with two below-reference participants. Saved aggregate prediction contrasts do not clearly distinguish formulations; this is not a formal equivalence test or independent validation of h.'}
(O/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(pd.DataFrame(groups)[['scope','diagnosis','n','below','above','pearson_r','spearman_rho']].to_string(index=False))
print(pd.DataFrame(contrasts).to_string(index=False))
