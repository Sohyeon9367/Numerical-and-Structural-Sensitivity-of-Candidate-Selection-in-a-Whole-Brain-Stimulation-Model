"""Prespecified-feature, participant-level new-source association and score pilot."""
from pathlib import Path
import os,json,hashlib
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import StratifiedKFold,KFold,LeaveOneGroupOut
from analyze_development import fit_predict,SEED
H=Path(__file__).resolve().parent;O=H.parents[1]/'results'/'multicenter';FEATURES=['negative_log_theta_alpha','logit_alpha']
def nuis(d,centers=True):
    v=[np.ones(len(d)),d.age_numeric.to_numpy(float),d.male.to_numpy(float),d.education_numeric.to_numpy(float)]
    if d.diagnostic.nunique()>1:v.append((d.diagnostic=='MCI').to_numpy(float))
    if centers:
        v.extend(pd.get_dummies(d.center,drop_first=True,dtype=float).to_numpy().T)
    return np.column_stack(v)
def association(d,feature,label):
    n=nuis(d);x=d[feature].to_numpy();x=(x-x.mean())/x.std(ddof=1);y=d.outcome.to_numpy();X=np.column_stack([n,x]);assert np.linalg.matrix_rank(X)==X.shape[1]
    fit=sm.OLS(y,X).fit();rob=fit.get_robustcov_results(cov_type='HC3');ci=rob.conf_int()[-1]
    xr=x-n@np.linalg.lstsq(n,x,rcond=None)[0];yr=y-n@np.linalg.lstsq(n,y,rcond=None)[0];r=stats.pearsonr(xr,yr).statistic
    result=dict(population=label,feature=feature,n=len(d),n_centers=d.center.nunique(),beta_per_SD=float(rob.params[-1]),ci_low=float(ci[0]),ci_high=float(ci[1]),p=float(rob.pvalues[-1]),partial_r=float(r),spearman_r=float(stats.spearmanr(x,y).statistic),r2=float(fit.rsquared),covariate_r2=float(sm.OLS(y,n).fit().rsquared))
    infl=fit.get_influence();diag=dict(population=label,feature=feature,shapiro_p=float(stats.shapiro(fit.resid).pvalue),BP_p=float(het_breuschpagan(fit.resid,X)[1]),max_leverage=float(infl.hat_matrix_diag.max()),Cook_over_4_n=int((infl.cooks_distance[0]>4/len(d)).sum()),max_VIF=float(max(variance_inflation_factor(X,i) for i in range(1,X.shape[1]))))
    return result,diag
def prediction(d,logo=False):
    n=nuis(d,centers=not logo);y=d.outcome.to_numpy();strata=d.center+'_'+d.diagnostic
    if logo:folds=list(LeaveOneGroupOut().split(d,groups=d.center));scheme='leave_center_out'
    elif strata.value_counts().min()>=5:folds=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(d,strata));scheme='fivefold_center_diagnosis'
    elif d.center.value_counts().min()>=5:folds=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(d,d.center));scheme='fivefold_center'
    else:folds=list(KFold(5,shuffle=True,random_state=SEED).split(d));scheme='fivefold'
    specs={'nuisance':[],'original_g':['original_g'],'monotonic':[FEATURES[0]],'ridge2':FEATURES};rows=[];coefs=[];foldmeta=[]
    for fold,(tr,te) in enumerate(folds):
        foldmeta.append(dict(fold=fold,n_train=len(tr),n_test=len(te),test_centers=sorted(d.iloc[te].center.unique().tolist()),train_ids=d.iloc[tr].participant_id.tolist(),test_ids=d.iloc[te].participant_id.tolist()))
        for model,cols in specs.items():
            x=d[cols].to_numpy();lam=0.
            if model=='ridge2':
                loss=[]
                for v in [.1,1.,10.,100.]:
                    ss=0.;nn=0
                    for aa,bb in KFold(4,shuffle=True,random_state=SEED+fold).split(tr):
                        a,b=tr[aa],tr[bb];p,_=fit_predict(n[a],n[b],x[a],x[b],y[a],v);ss+=np.square(p-y[b]).sum();nn+=len(b)
                    loss.append(ss/nn)
                lam=[.1,1.,10.,100.][int(np.argmin(loss))]
            p,b=fit_predict(n[tr],n[te],x[tr],x[te],y[tr],lam)
            for ix,pp in zip(te,p):rows.append(dict(participant_id=d.iloc[ix].participant_id,center=d.iloc[ix].center,diagnostic=d.iloc[ix].diagnostic,fold=fold,model=model,observed=y[ix],prediction=float(pp),penalty=lam,scheme=scheme))
            if model=='ridge2':coefs.append(dict(scheme=scheme,fold=fold,penalty=lam,**dict(zip(cols,b.tolist()))))
    out=pd.DataFrame(rows);summ=[];rng=np.random.default_rng(SEED);ids=sorted(d.participant_id);boot=rng.integers(0,len(ids),(2000,len(ids)))
    for model in specs:
        v=out[out.model==model].set_index('participant_id').loc[ids];base=out[out.model=='nuisance'].set_index('participant_id').loc[ids];y=v.observed.to_numpy();p=v.prediction.to_numpy();delta=(p-y)**2-(base.prediction.to_numpy()-y)**2;ci=np.quantile(delta[boot].mean(1),[.025,.975])
        summ.append(dict(scheme=scheme,center='ALL',model=model,n=len(v),rmse=float(np.sqrt(np.mean((p-y)**2))),mae=float(abs(p-y).mean()),r2=float(1-np.square(p-y).sum()/np.square(y-y.mean()).sum()),mse_minus_nuisance=float(delta.mean()),conditional_ci_low=float(ci[0]),conditional_ci_high=float(ci[1])))
        if logo:
            for center,q in v.groupby('center'):
                yy=q.observed.to_numpy();pp=q.prediction.to_numpy();summ.append(dict(scheme=scheme,center=center,model=model,n=len(q),rmse=float(np.sqrt(np.mean((pp-yy)**2))),mae=float(abs(pp-yy).mean()),r2=float(1-np.square(pp-yy).sum()/np.square(yy-yy.mean()).sum())))
    return out,summ,coefs,dict(scheme=scheme,folds=foldmeta)
def main():
    O.mkdir(parents=True,exist_ok=True)
    path=H.parents[1]/'data/D4_clinical_transfer/multicenter_participant_table.csv';before=hashlib.sha256(path.read_bytes()).hexdigest();data=pd.read_csv(path);d=data[data.complete_case&data.diagnostic.isin(['AD','MCI'])].reset_index(drop=True)
    assert d.participant_id.is_unique and d.global_subject_id.is_unique
    rows=[];diagnostics=[]
    for label,pop in [('AD+MCI',d),('AD',d[d.diagnostic=='AD']),('MCI',d[d.diagnostic=='MCI'])]:
        for f in FEATURES+['original_g']:a,b=association(pop,f,label);rows.append(a);diagnostics.append(b)
    results=pd.DataFrame(rows);results['p_holm']=np.nan
    for mask in [(results.population=='AD+MCI')&(results.feature!='negative_log_theta_alpha'),results.population!='AD+MCI']:
        results.loc[mask,'p_holm']=multipletests(results.loc[mask,'p'],method='holm')[1]
    results.to_csv(O/'associations.csv',index=False);pd.DataFrame(diagnostics).to_csv(O/'diagnostics.csv',index=False)
    centers=[]
    for center,q in d.groupby('center'):
        if len(q)>=15:
            a,_=association(q,FEATURES[0],center);centers.append(a)
    pd.DataFrame(centers).to_csv(O/'center_slopes.csv',index=False)
    summaries=[];coefs=[];schemes=[]
    for logo in [False,True]:
        if logo and (d.center.value_counts()>=15).sum()<2:continue
        p,s,b,f=prediction(d,logo);p.to_csv(O/('LOCO_predictions.csv' if logo else 'OOF_predictions.csv'),index=False);summaries.extend(s);coefs.extend(b);schemes.append(f)
    pd.DataFrame(summaries).to_csv(O/'prediction_summary.csv',index=False);pd.DataFrame(coefs).to_csv(O/'ridge_fold_coefficients.csv',index=False);(O/'fold_audit.json').write_text(json.dumps(schemes,indent=2))
    assert before==hashlib.sha256(path.read_bytes()).hexdigest()
    summary=dict(status='completed',n_primary=len(d),primary_population_counts=d.diagnostic.value_counts().to_dict(),n_centers=d.center.nunique(),participant_table_sha256=before,epochs_as_independent_units=False,new_score_deployed=False,stimulation_response_validated=False,original_manuscript_modified=False)
    (O/'analysis_summary.json').write_text(json.dumps(summary,indent=2));print(results.to_string(index=False));print(pd.DataFrame(summaries).query("center=='ALL'").to_string(index=False))
if __name__=='__main__':main()
