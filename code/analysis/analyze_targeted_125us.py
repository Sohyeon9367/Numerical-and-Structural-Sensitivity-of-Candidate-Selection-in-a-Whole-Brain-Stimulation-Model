"""Descriptive, paired grid sensitivity for the three outcome-selected cases."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
HREF=-1.3773487643001447

def main():
    status=json.loads((ROOT/'STATUS.json').read_text())
    assert status['status']=='COMPLETED' and status['completed_requests']==90
    assert json.loads((ROOT/'PILOT_FIDELITY.json').read_text())['passed']
    assert json.loads((ROOT/'OVERLAP_FIDELITY.json').read_text())['passed']
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    rows=[];hashes={}
    for p in sorted((ROOT/'production').glob('fine_*.json')):
        hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        rows.extend(json.loads(p.read_text())['records'])
    assert len(rows)==90
    key=lambda t:tuple(t[k] for k in ['group','index','rep','protocol'])
    by={key(r['task']):r for r in rows};assert len(by)==90
    conf=json.loads((ROOT/'simulation_source/contract.json').read_text())
    prot={p['id']:p for p in conf['protocols']}
    scores=[]
    def improvement(f):
        return abs(f['spectral']['baseline']['log_theta_alpha']-HREF)-abs(f['spectral']['online']['log_theta_alpha']-HREF)
    for r in rows:
        t=r['task'];sh=by[key(dict(t,protocol=prot[t['protocol']]['sham_id']))]
        assert r['seed']==sh['seed'] and r['template']==sh['template']
        scores.append({k:t[k] for k in ['group','index','rep','protocol','dt_ms']}|{'person':f"{t['group']}:{t['index']}",'score':improvement(r['features'])-improvement(sh['features']),'seed':r['seed'],'template':r['template']})
    fine=pd.DataFrame(scores)
    fine.to_csv(out/'per_task_spectral_scores.csv',index=False)
    assert fine.loc[fine.protocol.map(lambda p:prot[p]['kind']=='sham'),'score'].abs().max()==0
    old=pd.read_csv(ROOT/'original_analysis/per_task_scores.csv')
    old=old[(old.endpoint=='spectral')&(old.dt_ms==.25)]
    cases=json.loads((ROOT/'selected_cases.json').read_text())
    original=pd.read_csv(ROOT/'original_analysis/planned_contrasts_by_individual.csv')
    original=original[(original.endpoint=='spectral')&(original.contrast=='refinement_minus_fast2')]
    assert len(original)==24
    details=[];summ=[]
    for c in cases:
        o=old[old.person==c['person']].pivot(index='rep',columns='protocol',values='score')
        f=fine[fine.person==c['person']].pivot(index='rep',columns='protocol',values='score')
        left,right=c['left'],c['right'];reps=list(range(4,12))
        d0=(o[left]-o[right]).loc[reps].to_numpy()
        d1=(f[left]-f[right]).loc[reps].to_numpy()
        assert abs(d0.mean()-c['difference'])<1e-12
        original_array=json.loads(original.set_index('person').loc[c['person'],'per_repeat_differences'])
        assert np.max(np.abs(d0-original_array))<1e-12
        sg0=float((o[left]-o[right]).loc[[0,1]].mean())
        sg1=float((f[left]-f[right]).loc[[0,1]].mean())
        assert sg0>0
        for j,rep in enumerate(reps):
            details.append({'person':c['person'],'rep':rep,'quarter_refined_score':float(o.loc[rep,left]),'quarter_fast_score':float(o.loc[rep,right]),'fine_refined_score':float(f.loc[rep,left]),'fine_fast_score':float(f.loc[rep,right]),'quarter_difference':float(d0[j]),'fine_difference':float(d1[j]),'paired_grid_change':float(d1[j]-d0[j])})
        summ.append({'person':c['person'],'original_fast_choice':right,'original_refined_choice':left,'original_contribution_percent':100*c['difference']/original.difference.sum(),'quarter_mean_difference':float(d0.mean()),'fine_mean_difference':float(d1.mean()),'paired_grid_change':float((d1-d0).mean()),'quarter_path_SD':float(d0.std(ddof=1)),'fine_path_SD':float(d1.std(ddof=1)),'quarter_MCSE':float(d0.std(ddof=1)/np.sqrt(8)),'fine_MCSE':float(d1.std(ddof=1)/np.sqrt(8)),'paired_grid_change_MCSE':float((d1-d0).std(ddof=1)/np.sqrt(8)),'quarter_positive_paths':int((d0>0).sum()),'fine_positive_paths':int((d1>0).sum()),'fine_min':float(d1.min()),'fine_max':float(d1.max()),'quarter_selection_gap':sg0,'fine_selection_gap':sg1,'refined_selection_retained':bool(sg1>0),'n_evaluation_paths':8})
    pd.DataFrame(details).to_csv(out/'paired_evaluation_paths.csv',index=False)
    pd.DataFrame(summ).to_csv(out/'case_summary.csv',index=False)
    total0=float(original.difference.mean());total1=sum(s['fine_mean_difference'] for s in summ)/24
    result={'cases':summ,'original_24_case_mean_difference':total0,'fine_grid_fixed_policy_24_case_mean_difference':total1,'absolute_mean_grid_change':total1-total0,'relative_mean_grid_change_percent':100*(total1-total0)/total0,'identical_policy_pairs_with_algebraic_zero':21,'positive_case_means_at_fine_grid':sum(s['fine_mean_difference']>0 for s in summ),'retained_selection_choices':sum(s['refined_selection_retained'] for s in summ),'simulation_requests_newly_executed':90,'fidelity_validation_requests':3,'previously_available_fine_grid_requests_rerun':12,'unique_new_fine_grid_requests':78,'analysis_intent':'Post hoc outcome-informed targeted sensitivity; previously observed evaluation paths; no independent replication','original_primary_intervals_unchanged':True,'no_reselection_using_evaluation_scores':True,'no_new_confirmatory_inference':True,'raw_record_sha256':hashes}
    (out/'SUMMARY.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='raw_record_sha256'},indent=2))

if __name__=='__main__':main()
