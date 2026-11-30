"""Paired, model-conditional analysis of the frozen connectivity sensitivity."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
GROUPS=['HC','MCI','mild_AD','moderate_AD']
POLICIES=['Fast1','Fast2','Fast4','Top2Ref1','Top2Ref2','Ref2','Ref4']
HREF=-1.3773487643001447

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def scores(records,condition,protocols):
    key=lambda t:tuple(t[k] for k in ['group','index','rep','dt_ms','protocol'])
    by={key(r['task']):r for r in records}
    assert len(by)==len(records)
    rows=[]
    for r in records:
        t=r['task'];p=protocols[t['protocol']]
        sh=by[key(dict(t,protocol=p['sham_id']))]
        assert sh['seed']==r['seed'] and sh['template']==r['template']
        f=r['features'];s=sh['features']
        base={k:t[k] for k in ['group','index','rep','dt_ms','protocol','phase']}
        base.update(condition=condition,person=f"{t['group']}:{t['index']}",kind=p['kind'])
        fn=lambda a,b: abs(a['baseline']-HREF)-abs(a['online']-HREF)-abs(b['baseline']-HREF)+abs(b['online']-HREF)
        a={w:v['log_theta_alpha'] for w,v in f['spectral'].items()}
        b={w:v['log_theta_alpha'] for w,v in s['spectral'].items()}
        rows.append(base|{'endpoint':'spectral','score':fn(a,b)})
        for method in f['measurement']:
            rows.append(base|{'endpoint':method,'score':fn(f['measurement'][method],s['measurement'][method])})
        if p['kind']=='tACS' and p['frequency_hz'] in [10,40]:
            freq=str(p['frequency_hz']);roi=p['sensor_roi']
            aa=f['locking'][freq];bb=s['locking'][freq]
            v=aa['online'][roi]-aa['baseline'][roi]-bb['online'][roi]+bb['baseline'][roi]
            rows.append(base|{'endpoint':'locking_'+freq,'score':v})
    df=pd.DataFrame(rows)
    assert np.isfinite(df.score).all()
    assert np.max(np.abs(df[df.kind=='sham'].score))<1e-12
    return df[df.kind!='sham'].copy()

def rank(series):
    return sorted(series.index,key=lambda k:(-float(series.loc[k]),k))

def summarize(values,settings):
    values=np.asarray(values,dtype=float)
    strata=[np.flatnonzero(np.asarray(settings)==g) for g in GROUPS]
    assert all(len(s)==2 for s in strata)
    rng=np.random.default_rng(2026111691)
    ix=np.concatenate([rng.choice(s,(10000,2),replace=True) for s in strata],axis=1)
    means=values[ix].mean(axis=(1,2))
    rng=np.random.default_rng(2026111692)
    ix2=np.concatenate([rng.choice(s,(10000,2),replace=True) for s in strata],axis=1)
    jj=rng.integers(0,8,size=(10000,8,8))
    nested=values[ix2[:,:,None],jj].mean(axis=(1,2))
    return {'mean':float(values.mean()),'CI95':np.quantile(means,[.025,.975]).tolist(),
      'CI98_75_four_contrasts':np.quantile(means,[.00625,.99375]).tolist(),
      'nested_CI95':np.quantile(nested,[.025,.975]).tolist(),
      'nested_CI98_75':np.quantile(nested,[.00625,.99375]).tolist()}

def main():
    status=json.loads((ROOT/'STATUS.json').read_text())
    assert status['status']=='COMPLETED' and status['completed_requests']==2160
    OUT.mkdir(exist_ok=True)
    protocol_list=json.loads((ROOT/'simulation_source/contract.json').read_text())['protocols']
    protocols={p['id']:p for p in protocol_list}
    original=json.loads((ROOT/'original_subset_records.json').read_text())
    files=sorted((ROOT/'production').glob('structural_*.json'))
    altered=[r for p in files for r in json.loads(p.read_text())['records']]
    assert len(altered)==2160 and len(files)==144
    assert len(original)==2400
    df=pd.concat([scores(original,'original',protocols),scores(altered,'mixed',protocols)],ignore_index=True)
    df.to_csv(OUT/'paired_task_scores.csv',index=False)
    choices=[];contrasts=[];fine=[];grids=[]
    for (condition,person,endpoint),a in df.groupby(['condition','person','endpoint'],sort=True):
        candidates=sorted(a.protocol.unique());n=len(candidates)
        group=a.group.iloc[0]
        fast=a[(a.dt_ms==.5)&(a.rep<4)].pivot(index='protocol',columns='rep',values='score').reindex(candidates)
        ref=a[(a.dt_ms==.25)&(a.rep<4)].pivot(index='protocol',columns='rep',values='score').reindex(candidates)
        ev=a[(a.dt_ms==.25)&(a.rep>=4)].pivot(index='protocol',columns='rep',values='score').reindex(candidates)
        assert fast.shape==(n,4) and ref.shape==(n,4) and ev.shape==(n,8)
        assert np.isfinite(np.concatenate([fast.to_numpy(),ref.to_numpy(),ev.to_numpy()],axis=1)).all()
        policies={};shortlists={}
        for k in [1,2,4]:policies[f'Fast{k}']=rank(fast.iloc[:,:k].mean(1))[0]
        for k in [1,2]:
            shortlists[f'Top2Ref{k}']=rank(fast.iloc[:,:k].mean(1))[:2]
            policies[f'Top2Ref{k}']=rank(ref.loc[shortlists[f'Top2Ref{k}']].iloc[:,:k].mean(1))[0]
        for k in [2,4]:policies[f'Ref{k}']=rank(ref.iloc[:,:k].mean(1))[0]
        base={'condition':condition,'person':person,'group':group,'endpoint':endpoint}
        for policy,choice in policies.items():
            paths=ev.loc[choice].to_numpy()
            choices.append(base|{'policy':policy,'selected':choice,'heldout_score':float(paths.mean()),'path_MCSE':float(paths.std(ddof=1)/np.sqrt(8)),
                'regret':float(ev.mean(1).max()-paths.mean()),'per_path_scores':json.dumps(paths.tolist())})
        for name,left,right in [('refinement_minus_fast2','Top2Ref2','Fast2'),('fast4_minus_refinement','Fast4','Top2Ref2')]:
            v=ev.loc[policies[left]].to_numpy()-ev.loc[policies[right]].to_numpy()
            contrasts.append(base|{'contrast':name,'mean':float(v.mean()),'MCSE':float(v.std(ddof=1)/np.sqrt(8)),
              'left_choice':policies[left],'right_choice':policies[right],'different_choices':policies[left]!=policies[right],
              'positive_paths':int((v>0).sum()),'per_path_differences':json.dumps(v.tolist())})
        delta=fast.to_numpy()-ref.to_numpy();sd=ev.std(axis=1,ddof=1).to_numpy()
        rms=np.sqrt(np.mean(delta**2,axis=1))
        grids.append(base|{'median_paired_grid_RMS':float(np.median(rms)),'median_noise_SD':float(np.median(sd)),
          'median_grid_to_noise_ratio':float(np.median(rms/sd))})
        ff=a[a.dt_ms==.125]
        if len(ff):
            rec=base.copy()
            for reps,bank in [([0,1],'selection'),([4,5],'evaluation')]:
                f=ff[ff.rep.isin(reps)].groupby('protocol').score.mean().reindex(candidates)
                r=a[(a.dt_ms==.25)&a.rep.isin(reps)].groupby('protocol').score.mean().reindex(candidates)
                assert len(f.dropna())==n
                rec[bank+'_leader_retained']=rank(f)[0]==rank(r)[0]
                rec[bank+'_max_abs_score_change']=float(np.max(np.abs(f-r)))
            fsel=ff[ff.rep.isin([0,1])].groupby('protocol').score.mean()
            refined125=rank(fsel.loc[shortlists['Top2Ref2']])[0]
            rec['refined_commitment_retained']=refined125==policies['Top2Ref2']
            rec['refined_choice_025']=policies['Top2Ref2'];rec['refined_choice_0125']=refined125
            fine.append(rec)
    c=pd.DataFrame(choices);d=pd.DataFrame(contrasts)
    c.to_csv(OUT/'locked_policy_evaluation.csv',index=False)
    d.to_csv(OUT/'per_case_contrasts.csv',index=False)
    pd.DataFrame(grids).to_csv(OUT/'grid_noise_scales.csv',index=False)
    pd.DataFrame(fine).to_csv(OUT/'finer_grid_sensitivity.csv',index=False)
    # Reconstructed original choices must equal the archived implementation.
    old=pd.read_csv(ROOT.parent/'D7_benchmark_evaluation/locked_policy_evaluation.csv')
    old=old[old.policy.isin(POLICIES)].set_index(['person','endpoint','policy'])
    checks=c[c.condition=='original'].set_index(['person','endpoint','policy'])
    prev=old.loc[checks.index]
    np.testing.assert_allclose(checks.heldout_score,prev.heldout_score,atol=1e-12)
    assert (checks.selected==prev.selected).all(),'Canonical-tie reconstruction differs; inspect before reporting'
    # Only the four declared spectral contrasts receive the new family adjustment.
    summaries=[];spectral=d[d.endpoint=='spectral']
    for name in ['refinement_minus_fast2','fast4_minus_refinement']:
        original=spectral[(spectral.condition=='original')&(spectral.contrast==name)].sort_values('person')
        mixed=spectral[(spectral.condition=='mixed')&(spectral.contrast==name)].sort_values('person')
        assert original.person.tolist()==mixed.person.tolist()
        ov=np.stack([json.loads(v) for v in original.per_path_differences]);mv=np.stack([json.loads(v) for v in mixed.per_path_differences])
        for label,v in [('mixed',mv),('mixed_minus_original',mv-ov)]:
            summaries.append({'condition':label,'contrast':name,'n':8,**summarize(v,mixed.group.to_numpy())})
    dump(OUT/'planned_sensitivity_summary.json',summaries)
    agreement=[]
    for endpoint in sorted(c.endpoint.unique()):
        for policy in POLICIES:
            a=c[(c.condition=='original')&(c.endpoint==endpoint)&(c.policy==policy)].sort_values('person')
            b=c[(c.condition=='mixed')&(c.endpoint==endpoint)&(c.policy==policy)].sort_values('person')
            agreement.append({'endpoint':endpoint,'policy':policy,'n':8,'same_choice':int(np.sum(a.selected.to_numpy()==b.selected.to_numpy()))})
    pd.DataFrame(agreement).to_csv(OUT/'connectivity_choice_agreement.csv',index=False)
    policy_summary=c.groupby(['condition','endpoint','policy'],as_index=False).agg(mean_heldout_score=('heldout_score','mean'),mean_regret=('regret','mean'))
    policy_summary.to_csv(OUT/'policy_summary.csv',index=False)
    summary={'runs':2160,'original_reused_requests':2400,'fidelity_requests_separate':3,'subjects':8,
      'finer_grid_subjects':4,'all_frozen_requests_complete':True,'all_scores_finite':True,'archived_original_choices_and_scores_reproduced':True,
      'no_outcome_exclusions':True,'sampling_unit':'paired virtual realization within four synthetic settings',
      'four_contrast_adjustment':'98.75% percentile intervals, Bonferroni across four new spectral sensitivity contrasts',
      'nested_resampling':'same resampled path indices for both conditions and every paired policy; fixed selection choices',
      'scope':'one fixed weighted-connectivity perturbation; conditional on selected cases, noise banks and model family',
      'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'human_verification':False}
    dump(OUT/'ANALYSIS_SUMMARY.json',summary)
    print(json.dumps(summaries,indent=2))
    print(pd.DataFrame(agreement).query("endpoint=='spectral'").to_string(index=False))
    print(spectral[['condition','person','contrast','mean','MCSE','different_choices']].to_string(index=False))

if __name__=='__main__':main()
