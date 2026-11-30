"""Evaluate frozen candidate policies on the untouched noise bank."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
GROUPS=['HC','MCI','mild_AD','moderate_AD']
HREF=-1.3773487643001447

def dump(path,obj):
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,np.generic):return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    path.write_text(json.dumps(clean(obj),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def bootstrap(values,settings,seed,draws=10000):
    rng=np.random.default_rng(seed)
    values=np.asarray(values);settings=np.asarray(settings)
    by=[np.flatnonzero(settings==g) for g in GROUPS]
    assert all(len(x)==6 for x in by)
    indices=np.concatenate([rng.choice(ix,(draws,len(ix)),replace=True) for ix in by],axis=1)
    means=values[indices].mean(1)
    return {'mean':float(values.mean()),'CI95':np.quantile(means,[.025,.975]).tolist(),'familywise_two_contrasts_CI97_5':np.quantile(means,[.0125,.9875]).tolist(),'draws':draws,'seed':seed}

def main():
    status=json.loads((ROOT/'STATUS.json').read_text())
    assert status['status']=='COMPLETED' and status['completed_requests']==6240
    OUT.mkdir(exist_ok=True)
    config=json.loads((ROOT/'simulation/extension_contract.json').read_text())
    protocols={p['id']:p for p in config['protocols']}
    files=sorted((ROOT/'production/groups').glob('*.json'))
    records=[];times=[];input_hashes={}
    for p in files:
        raw=p.read_bytes();input_hashes[str(p)]=hashlib.sha256(raw).hexdigest()
        data=json.loads(raw);records.extend(data['records'])
        t=data['records'][0]['task']
        times.append({k:t[k] for k in ['group','index','rep','dt_ms','phase']}|{'group_key':data['group_key'],'wall_s':data['metadata']['decision_job_wall_s_including_features'],'n_candidates':len(data['records'])})
    assert len(records)==6240 and len(files)==416
    key=lambda t:tuple(t[k] for k in ['group','index','rep','dt_ms','protocol'])
    by={key(r['task']):r for r in records};assert len(by)==6240
    rows=[];branches=[]
    for r in records:
        t=r['task'];p=protocols[t['protocol']]
        sh=by[key(dict(t,protocol=p['sham_id']))]
        assert r['seed']==sh['seed'] and r['template']==sh['template']
        base={k:t[k] for k in ['group','index','rep','dt_ms','phase','protocol']}
        base|={'template':r['template'],'kind':p['kind'],'frequency':p['frequency_hz'],'person':f"{t['group']}:{t['index']}"}
        f=r['features'];s=sh['features']
        score=lambda a,b:abs(a['baseline']-HREF)-abs(a['online']-HREF)-abs(b['baseline']-HREF)+abs(b['online']-HREF)
        a={w:v['log_theta_alpha'] for w,v in f['spectral'].items()}
        b={w:v['log_theta_alpha'] for w,v in s['spectral'].items()}
        rows.append(base|{'endpoint':'spectral','score':score(a,b)})
        branches.append(base|{'baseline_log_ratio':a['baseline'],'online_log_ratio':a['online'],'baseline_above_hHC':a['baseline']>HREF,'online_above_hHC':a['online']>HREF})
        for method in f['measurement']:
            rows.append(base|{'endpoint':method,'score':score(f['measurement'][method],s['measurement'][method])})
        if p['kind']=='tACS' and p['frequency_hz'] in [10,40]:
            freq=str(p['frequency_hz']);roi=p['sensor_roi']
            aa=f['locking'][freq];bb=s['locking'][freq]
            val=aa['online'][roi]-aa['baseline'][roi]-bb['online'][roi]+bb['baseline'][roi]
            rows.append(base|{'endpoint':f'locking_{freq}','score':val})
    df=pd.DataFrame(rows);df.to_csv(OUT/'per_task_scores.csv',index=False)
    pd.DataFrame(branches).to_csv(OUT/'branch_occupancy.csv',index=False)
    timing=pd.DataFrame(times);timing.to_csv(OUT/'production_job_times.csv',index=False)
    null=df[df.kind=='sham'];nullmax=float(np.max(np.abs(null.score)))
    assert nullmax<1e-12
    df=df[df.kind!='sham'].copy()
    choices=[];contrasts=[];finer=[];measurement=[];replay=[];nested=[];error_scales=[]
    for (person,endpoint),a in df.groupby(['person','endpoint'],sort=True):
        g=a.group.iloc[0];index=int(a['index'].iloc[0])
        candidates=sorted(a.protocol.unique())
        assert len(candidates)==(3 if endpoint.startswith('locking') else 14)
        fast=a[(a.dt_ms==.5)&(a.rep<4)].pivot(index='protocol',columns='rep',values='score').reindex(candidates)
        ref=a[(a.dt_ms==.25)&(a.rep<4)].pivot(index='protocol',columns='rep',values='score').reindex(candidates)
        test=a[(a.dt_ms==.25)&(a.rep>=4)].pivot(index='protocol',columns='rep',values='score').reindex(candidates)
        assert fast.shape==(len(candidates),4) and ref.shape==fast.shape and test.shape==(len(candidates),8)
        assert not fast.isna().any().any() and not ref.isna().any().any() and not test.isna().any().any()
        # Descriptive separation of paired grid discrepancies from variability
        # across independent stochastic realizations, retaining the individual
        # as the sampling unit. This does not estimate error to an exact solution.
        grid_difference=fast.to_numpy()-ref.to_numpy()
        grid_rms=np.sqrt(np.mean(grid_difference**2,axis=1))
        noise_sd=test.std(axis=1,ddof=1).to_numpy()
        for j,candidate in enumerate(candidates):
            error_scales.append({'person':person,'group':g,'index':index,'endpoint':endpoint,'candidate':candidate,'paired_grid_RMS':float(grid_rms[j]),'mean_grid_difference':float(grid_difference[j].mean()),'heldout_noise_SD':float(noise_sd[j]),'evaluation_mean_MC_standard_error':float(noise_sd[j]/np.sqrt(8)),'grid_RMS_over_noise_SD':float(grid_rms[j]/noise_sd[j]) if noise_sd[j]>0 else None,'n_paired_selection_repeats':4,'n_independent_evaluation_repeats':8})
        rank=lambda v:list(v.sort_values(ascending=False,kind='stable').index)
        policies={};shortlists={}
        for k in [1,2,4]:policies[f'Fast{k}']=rank(fast.iloc[:,:k].mean(1))[0]
        for k in [1,2]:
            shortlist=rank(fast.iloc[:,:k].mean(1))[:2]
            policies[f'Top2Ref{k}']=rank(ref.loc[shortlist].iloc[:,:k].mean(1))[0]
            shortlists[f'Top2Ref{k}']=shortlist
            if endpoint in ['spectral','locking_10','locking_40']:
                selected=sorted(shortlist+[next(p['id'] for p in protocols.values() if p['kind']=='sham')])
                for rep in range(k):
                    replay.append({'group':g,'index':index,'rep':rep,'noise_seed':config['noise_seeds'][rep],'dt_ms':.25,'protocols':selected,'mapping':'primary','endpoint':endpoint,'policy':f'Top2Ref{k}','purpose':'measured subset decision-job timing; previously evaluated selection noise only'})
        for k in [2,4]:policies[f'Ref{k}']=rank(ref.iloc[:,:k].mean(1))[0]
        mean_test=test.mean(1);best=rank(mean_test)[0]
        for policy,selected in policies.items():
            shortlist=shortlists.get(policy,[selected])
            choices.append({'person':person,'group':g,'index':index,'endpoint':endpoint,'policy':policy,'selected':selected,'shortlist':json.dumps(shortlist),'heldout_score':float(mean_test[selected]),'evaluation_bank_mean_best':best,'evaluation_bank_regret':float(mean_test.max()-mean_test[selected]),'heldout_mean_best_in_shortlist':float(mean_test.loc[shortlist].max()),'evaluation_bank_winner_in_shortlist':best in shortlist,'selection_and_evaluation_independent':True,'n_evaluation_repeats':8})
        choices.append({'person':person,'group':g,'index':index,'endpoint':endpoint,'policy':'UniformRandomExpectation','selected':None,'shortlist':None,'heldout_score':float(mean_test.mean()),'evaluation_bank_mean_best':best,'evaluation_bank_regret':float(mean_test.max()-mean_test.mean()),'n_evaluation_repeats':8})
        for name,left,right in [('refinement_minus_fast2','Top2Ref2','Fast2'),('fast4_minus_refinement','Fast4','Top2Ref2')]:
            difference=test.loc[policies[left]].to_numpy()-test.loc[policies[right]].to_numpy()
            contrasts.append({'person':person,'group':g,'index':index,'endpoint':endpoint,'contrast':name,'difference':float(difference.mean()),'left':policies[left],'right':policies[right],'per_repeat_differences':json.dumps(difference.tolist())})
        fine=a[(a.dt_ms==.125)&a.rep.isin([0,1,4,5])]
        if len(fine):
            for reps,label in [([0,1],'selection'),([4,5],'evaluation')]:
                ff=fine[fine.rep.isin(reps)].groupby('protocol').score.mean().reindex(candidates)
                rr=a[(a.dt_ms==.25)&a.rep.isin(reps)].groupby('protocol').score.mean().reindex(candidates)
                rrank=rank(rr);frank=rank(ff)
                finer.append({'person':person,'group':g,'endpoint':endpoint,'bank':label,'max_abs_score_difference':float(np.max(np.abs(ff-rr))),'spearman':float(spearmanr(ff,rr).statistic),'top1_match':rrank[0]==frank[0],'top2_recall':len(set(rrank[:2])&set(frank[:2]))/2,'fine_winner':frank[0],'quarter_ms_winner':rrank[0]})
    choices=pd.DataFrame(choices);contrasts=pd.DataFrame(contrasts)
    choices.to_csv(OUT/'locked_policy_evaluation.csv',index=False)
    contrasts.to_csv(OUT/'planned_contrasts_by_individual.csv',index=False)
    pd.DataFrame(finer).to_csv(OUT/'finer_grid_assessment.csv',index=False)
    dump(OUT/'TIMING_REPLAY_TASKS.json',replay)
    for (endpoint,name),a in contrasts.groupby(['endpoint','contrast'],sort=True):
        result=bootstrap(a.difference.to_numpy(),a.group.to_numpy(),2026111191)
        nested.append({'endpoint':endpoint,'contrast':name,**result,'multiplicity_family':'two planned primary spectral contrasts' if endpoint=='spectral' else 'secondary exploratory endpoint; intervals pointwise across endpoints','unit':'virtual realization; conditional on the fixed synthetic model','n':len(a)})
    dump(OUT/'planned_contrast_summary.json',nested)
    # Finite evaluation-bank uncertainty, preserving paired candidates/policies.
    rng=np.random.default_rng(2026111192);mc=[]
    for name,a in contrasts[contrasts.endpoint=='spectral'].groupby('contrast'):
        values=np.stack([json.loads(v) for v in a.per_repeat_differences])
        settings=a.group.to_numpy();bygroup=[np.flatnonzero(settings==g) for g in GROUPS]
        means=[]
        for _ in range(10000):
            ii=np.concatenate([rng.choice(ix,len(ix),replace=True) for ix in bygroup])
            jj=rng.integers(0,8,size=(len(ii),8))
            means.append(values[ii[:,None],jj].mean())
        mc.append({'contrast':name,'mean':float(values.mean()),'nested_individual_and_repeat_CI95':np.quantile(means,[.025,.975]).tolist(),'draws':10000,'seed':2026111192})
    dump(OUT/'finite_noise_bank_sensitivity.json',mc)
    scales=pd.DataFrame(error_scales)
    scales.to_csv(OUT/'grid_and_noise_scales_by_candidate.csv',index=False)
    scales.groupby(['person','group','endpoint'],as_index=False)[['paired_grid_RMS','heldout_noise_SD','grid_RMS_over_noise_SD']].median().to_csv(OUT/'grid_and_noise_scales_by_individual.csv',index=False)
    for person,a in choices.groupby('person'):
        for policy in ['Fast2','Top2Ref2','Fast4']:
            b=a[a.policy==policy].set_index('endpoint')
            for method in ['common50_normalized_mean','common50_mean_log']:
                measurement.append({'person':person,'policy':policy,'method':method,'same_choice_as_common50_global':b.loc[method,'selected']==b.loc['common50_global','selected'],'global_choice':b.loc['common50_global','selected'],'alternative_choice':b.loc[method,'selected']})
    pd.DataFrame(measurement).to_csv(OUT/'measurement_choice_sensitivity.csv',index=False)
    summary={'production_runs':len(records),'groups':len(files),'unique_requests':len(by),'participants':df.person.nunique(),'settings':df.groupby('group').person.nunique().to_dict(),'primary_spectral_candidates':14,'locking_candidates_per_frequency':3,'sham_algebraic_self_contrast_is_zero':True,'maximum_numerical_sham_self_contrast':nullmax,'reference_unchanged':HREF,'clinical_outcomes_used':False,'original_clinical_estimates_modified':False,'new_results_intent':'later-planned independent numerical assessment; no clinical efficacy validation','input_hashes':input_hashes,'timing_replays_pending':True}
    dump(OUT/'ANALYSIS_SUMMARY.json',summary)
    print(json.dumps({'analyses_complete':True,'participants':24,'requests':6240,'primary_spectral_contrasts':[r for r in nested if r['endpoint']=='spectral']},indent=2))

if __name__=='__main__':main()
