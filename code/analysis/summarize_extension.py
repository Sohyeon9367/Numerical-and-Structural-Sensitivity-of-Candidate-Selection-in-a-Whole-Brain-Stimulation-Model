"""Descriptive policy, finer-grid, measurement and actual-cost summaries.

The two primary contrasts are read unchanged from the frozen analysis.
Additional summaries are exploratory and do not select a new objective.
"""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from analyze_extension import bootstrap,dump,GROUPS,HREF

R=Path(__file__).resolve().parent;O=R/'analysis'

def main():
    assert json.loads((R/'STATUS.json').read_text())['status']=='COMPLETED'
    assert json.loads((R/'timing_replays/STATUS.json').read_text())['complete']
    scores=pd.read_csv(O/'per_task_scores.csv');scores=scores[scores.kind!='sham']
    choices=pd.read_csv(O/'locked_policy_evaluation.csv')
    fixed=json.loads((R/'DEVELOPMENT_60S_FIXED_COMPARATOR.json').read_text())
    aux=[]
    for (person,endpoint),a in scores.groupby(['person','endpoint'],sort=True):
        group=a.group.iloc[0];diagnosis='AD' if group.endswith('_AD') else group
        # Aggregation sensitivities have no independently predefined development
        # objective, so no development-fixed rule is imputed for those endpoints.
        if endpoint not in ['spectral','locking_10','locking_40']:continue
        rule=next(t for t in fixed['rules'] if t['development_diagnosis']==diagnosis and t['endpoint']==endpoint)
        test=a[(a.dt_ms==.25)&(a.rep>=4)].groupby('protocol').score.mean()
        selected=rule['candidate'];assert selected in test.index
        aux.append({'person':person,'group':group,'index':int(a['index'].iloc[0]),'endpoint':endpoint,'policy':'Development60','selected':selected,'shortlist':json.dumps([selected]),'heldout_score':float(test[selected]),'evaluation_bank_regret':float(test.max()-test[selected]),'n_evaluation_repeats':8,'auxiliary_exploratory':True})
    pd.DataFrame(aux).to_csv(O/'auxiliary_development_fixed_evaluation.csv',index=False)
    allchoices=pd.concat([choices,pd.DataFrame(aux)],ignore_index=True)
    times=pd.read_csv(O/'production_job_times.csv');replays={}
    for file in (R/'timing_replays').glob('*.json'):
        if file.name in ['PLAN.json','STATUS.json']:continue
        d=json.loads(file.read_text());s=d['specification']
        ident=(s['group'],s['index'],s['rep'],tuple(sorted(s['protocols'])))
        assert ident not in replays;replays[ident]=d['wall_s_including_features']
    config=json.loads((R/'simulation/extension_contract.json').read_text());sham=next(p['id'] for p in config['protocols'] if p['kind']=='sham')
    costs=[]
    for person,a in allchoices[allchoices.endpoint=='spectral'].groupby('person'):
        group=a.group.iloc[0];index=int(a['index'].iloc[0]);tm=times[(times.group==group)&(times['index']==index)&(times.rep<4)]
        def full(dt,k):
            z=tm[(tm.dt_ms==dt)&(tm.rep<k)];assert len(z)==k and z.n_candidates.eq(15).all();return float(z.wall_s.sum())
        baseline=full(.25,4)
        for row in a.to_dict('records'):
            policy=row['policy']
            if policy.startswith('Fast'):value=full(.5,int(policy[4:]))
            elif policy.startswith('Ref'):value=full(.25,int(policy[3:]))
            elif policy.startswith('Top2Ref'):
                k=int(policy[-1]);ids=tuple(sorted(json.loads(row['shortlist'])+[sham]));value=full(.5,k)
                value+=sum(replays[group,index,rep,ids] for rep in range(k))
            else:assert policy in ['UniformRandomExpectation','Development60'];value=0.
            costs.append({'person':person,'group':group,'policy':policy,'decision_worker_s':value,'relative_to_Ref4_percent':100*value/baseline,'historical_development_and_optional_response_acquisition_excluded':True})
    costs=pd.DataFrame(costs);costs.to_csv(O/'spectral_decision_costs.csv',index=False)
    summary=[]
    for (endpoint,policy),a in allchoices.groupby(['endpoint','policy'],sort=True):
        assert len(a)==24
        row={'endpoint':endpoint,'policy':policy,'n':24,'mean_heldout_score':float(a.heldout_score.mean()),'mean_evaluation_bank_regret':float(a.evaluation_bank_regret.mean()),'regret_CI95_pointwise':bootstrap(a.evaluation_bank_regret,a.group,2026111191)['CI95'],'score_CI95_pointwise':bootstrap(a.heldout_score,a.group,2026111191)['CI95']}
        if endpoint=='spectral':
            t=costs[costs.policy==policy];assert len(t)==24
            row|={'mean_decision_worker_s':float(t.decision_worker_s.mean()),'mean_relative_to_Ref4_percent':float(t.relative_to_Ref4_percent.mean())}
        summary.append(row)
    dump(O/'policy_summary.json',summary)
    # Keep policy differences supplementary; these are not additions to the
    # two preproduction primary contrasts or their adjustment family.
    dev=[]
    for endpoint in ['spectral','locking_10','locking_40']:
        a=allchoices[allchoices.endpoint==endpoint].pivot(index=['person','group'],columns='policy',values='heldout_score')
        for left in ['Fast2','Top2Ref2','Fast4']:
            v=a[left]-a.Development60
            dev.append({'endpoint':endpoint,'contrast':left+' minus scope-matched development-fixed','exploratory':True,**bootstrap(v.to_numpy(),a.index.get_level_values('group').to_numpy(),2026111191)})
    dump(O/'auxiliary_development_comparisons.json',dev)
    finer=[];rankdiag=[];measures=[]
    for (person,endpoint),a in scores.groupby(['person','endpoint'],sort=True):
        group=a.group.iloc[0];index=int(a['index'].iloc[0]);ids=sorted(a.protocol.unique())
        rank=lambda s:sorted(ids,key=lambda p:(-s[p],p))
        means=lambda dt,reps:a[(a.dt_ms==dt)&a.rep.isin(reps)].groupby('protocol').score.mean().to_dict()
        if a.dt_ms.eq(.125).any():
            q=means(.25,[0,1]);f=means(.125,[0,1]);fast=means(.5,[0,1]);test=means(.125,[4,5]);short=rank(fast)[:2]
            quarter=sorted(short,key=lambda p:(-q[p],p))[0];fine=sorted(short,key=lambda p:(-f[p],p))[0]
            finer.append({'person':person,'group':group,'endpoint':endpoint,'quarter_refined_choice':quarter,'finer_refined_choice':fine,'same_refined_choice':quarter==fine,'fine_two_path_evaluation_difference':test[fine]-test[quarter],'quarter_choice_score_grid_difference':test[quarter]-means(.25,[4,5])[quarter]})
        if endpoint in ['common50_global','common50_normalized_mean','common50_mean_log']:
            for reps,label in [([0,1],'selection_mean2'),(list(range(4,12)),'evaluation_mean8')]:
                z=means(.25,reps)
                rankdiag.append({'person':person,'group':group,'endpoint':endpoint,'bank':label,'candidate_scores':z})
    pd.DataFrame(finer).to_csv(O/'finer_grid_locked_choices.csv',index=False)
    for person in scores.person.unique():
        bank={v['endpoint']:v['candidate_scores'] for v in rankdiag if v['person']==person and v['bank']=='evaluation_mean8'}
        group=scores[scores.person==person].group.iloc[0];ids=sorted(bank['common50_global']);base=np.array([bank['common50_global'][i] for i in ids]);assert base.std(ddof=1)>0
        for method in ['common50_normalized_mean','common50_mean_log']:
            alt=np.array([bank[method][i] for i in ids])
            measures.append({'person':person,'group':group,'method':method,'heldout_candidate_rank_rho':float(spearmanr(base,alt).statistic),'heldout_candidate_SD_ratio_to_global':float(alt.std(ddof=1)/base.std(ddof=1)),'heldout_candidate_score_RMS_difference':float(np.sqrt(np.mean((alt-base)**2)))})
    pd.DataFrame(measures).to_csv(O/'measurement_rank_scale_sensitivity.csv',index=False)
    # One baseline mean per realization, using its eight evaluation sham paths.
    baseline=[];perpath=[]
    for file in (R/'production/groups').glob('*.json'):
        data=json.loads(file.read_text())
        rec=next(v for v in data['records'] if v['task']['protocol']==sham);t=rec['task']
        if t['dt_ms']!=.25 or t['rep']<4:continue
        values={'spectral':rec['features']['spectral']['baseline']['log_theta_alpha']}
        values.update({k:v['baseline'] for k,v in rec['features']['measurement'].items()})
        for method,value in values.items():perpath.append({'person':f"{t['group']}:{t['index']}",'group':t['group'],'rep':t['rep'],'method':method,'baseline_log_ratio':value,'above_reference':value>HREF})
    z=pd.DataFrame(perpath);z.to_csv(O/'measurement_baseline_branches_by_path.csv',index=False)
    z=z.groupby(['person','group','method'],as_index=False).baseline_log_ratio.mean();z['above_reference']=z.baseline_log_ratio>HREF
    z.to_csv(O/'measurement_baseline_branches_by_realization.csv',index=False)
    dump(O/'supplementary_summary_audit.json',{'status':'completed descriptive extension summaries','original_primary_contrast_file_sha256':hashlib.sha256((O/'planned_contrast_summary.json').read_bytes()).hexdigest(),'development_fixed_rule_sha256':hashlib.sha256((R/'DEVELOPMENT_60S_FIXED_COMPARATOR.json').read_bytes()).hexdigest(),'spectral_cost_only':True,'n_virtual_realizations':24})
    print(json.dumps({'policy_rows':len(summary),'finer_grid_locked_assessments':len(finer),'primary_contrasts_unchanged':True}))

if __name__=='__main__':main()
