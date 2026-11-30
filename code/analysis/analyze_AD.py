from pathlib import Path
import sys,json,hashlib,os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
H=Path(__file__).resolve().parent;R=H.parent;S=H;sys.path.insert(0,str(S));O=H.parent/'analysis';O.mkdir(exist_ok=True)
import pandas as pd,numpy as np
from analyze_multicenter import prediction,association,FEATURES
d0=pd.read_csv(S/'multicenter_results/participant_table.csv');d=d0[d0.complete_case&d0.diagnostic.eq('AD')].reset_index(drop=True);assert len(d)==201
summ=[];coefs=[];folds=[]
for logo in [False,True]:
    p,s,b,f=prediction(d,logo);p.to_csv(O/('AD_LOCO_predictions.csv' if logo else 'AD_OOF_predictions.csv'),index=False);summ.extend(s);coefs.extend(b);folds.append(f)
pd.DataFrame(summ).to_csv(O/'AD_prediction_summary.csv',index=False);pd.DataFrame(coefs).to_csv(O/'AD_ridge_fold_coefficients.csv',index=False);(O/'AD_fold_audit.json').write_text(json.dumps(folds,indent=2))
centers=[]
for center,q in d.groupby('center'):
    for feat in FEATURES+['original_g']:
        if len(q)>=10:a,_=association(q,feat,center);centers.append(a)
pd.DataFrame(centers).to_csv(O/'AD_center_associations.csv',index=False)
desc=[]
for center,q in [('ALL',d)]+list(d.groupby('center')):
    row=dict(center=center,n=len(q),female=int((q.male==0).sum()),male=int((q.male==1).sum()),MMSE_min=float(q.outcome.min()),MMSE_max=float(q.outcome.max()))
    for k in ['age_numeric','education_numeric','outcome','n_epochs','negative_log_theta_alpha','original_g']:row[k+'_mean']=float(q[k].mean());row[k+'_SD']=float(q[k].std(ddof=1))
    desc.append(row)
pd.DataFrame(desc).to_csv(O/'AD_demographics.csv',index=False)
target=d[['participant_id','center','diagnostic','outcome','age_numeric','education_numeric','male','negative_log_theta_alpha','logit_alpha','original_g','n_epochs']];target.to_csv(O/'AD_validation_participants.csv',index=False)
(O/'AD_analysis_audit.json').write_text(json.dumps(dict(status='computed; post hoc author-requested AD-specific validation framing',n_AD=len(d),n_centers=d.center.nunique(),source_sha256=hashlib.sha256((S/'multicenter_results/participant_table.csv').read_bytes()).hexdigest(),amendment_sha256=hashlib.sha256((H/'AD_VALIDATION_AMENDMENT.txt').read_bytes()).hexdigest(),previous_pooled_results_preserved=True,new_score_adopted=False),indent=2))
print(pd.DataFrame(summ).query("center=='ALL'").to_string(index=False));print(pd.DataFrame(desc).head(1).to_string(index=False))
