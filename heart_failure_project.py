from pathlib import Path
import json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)

RANDOM_STATE=42
TARGET='Readmitted_30_Days'
ID_COL='Patient_ID'
BASE_DIR=Path(__file__).resolve().parent
DATA_PATH=Path(os.getenv('HF_DATA_PATH', BASE_DIR/'dataset_12000_records.csv'))
OUT=Path(os.getenv('HF_OUTPUT_DIR', BASE_DIR/'outputs'))
OUT.mkdir(parents=True, exist_ok=True)


def py(v):
    if isinstance(v, dict): return {str(k): py(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [py(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return None if np.isnan(v) else float(v)
    if isinstance(v, (np.bool_,)): return bool(v)
    return v

def metrics(model, X, y):
    pred=model.predict(X)
    prob=model.predict_proba(X)[:,1]
    return {
      'Accuracy': accuracy_score(y,pred),
      'Precision': precision_score(y,pred,zero_division=0),
      'Recall': recall_score(y,pred,zero_division=0),
      'F1': f1_score(y,pred,zero_division=0),
      'ROC-AUC': roc_auc_score(y,prob),
      'Confusion_Matrix': confusion_matrix(y,pred,labels=[0,1]).tolist()
    }, pred, prob

def main():
    df=pd.read_csv(DATA_PATH)
    assert TARGET in df.columns
    assert set(df[TARGET].unique())=={0,1}
    # Inspection
    cat_all=df.select_dtypes(exclude=np.number).columns.tolist()
    num_all=df.select_dtypes(include=np.number).columns.tolist()
    counts=df[TARGET].value_counts().sort_index()
    class_dist=pd.DataFrame({'Class':counts.index,'Count':counts.values})
    class_dist['Percentage']=100*class_dist['Count']/len(df)
    class_dist.to_csv(OUT/'target_distribution.csv',index=False)
    dtypes=pd.DataFrame({'Column':df.columns,'Data_Type':df.dtypes.astype(str).values,
                         'Missing':df.isna().sum().values,'Unique':df.nunique(dropna=False).values})
    dtypes.to_csv(OUT/'schema_quality.csv',index=False)
    df.describe(include='all').transpose().to_csv(OUT/'descriptive_statistics.csv')
    categorical_uniques={c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in cat_all if c!=ID_COL}
    # data quality / plausibility
    broad_ranges={
      'Age':(0,120),'BMI':(10,80),'Exercise_Frequency':(0,7),'Ejection_Fraction':(0,100),
      'Systolic_BP':(50,300),'Diastolic_BP':(30,200),'Heart_Rate':(20,250),
      'Oxygen_Saturation':(0,100),'Creatinine':(0,20),'Sodium':(100,180),
      'Potassium':(1.5,10),'Hemoglobin':(3,25),'Blood_Glucose':(20,1000),
      'BNP':(0,10000),'Length_of_Stay':(0,365),'Previous_HF_Admissions':(0,100),
      'Previous_Hospital_Admissions':(0,100),'NYHA_Class':(1,4)}
    range_checks=[]
    for c,(lo,hi) in broad_ranges.items():
        invalid=int(((df[c]<lo)|(df[c]>hi)).sum())
        range_checks.append({'Column':c,'Observed_Min':df[c].min(),'Observed_Max':df[c].max(),
                             'Broad_Plausible_Min':lo,'Broad_Plausible_Max':hi,'Outside_Broad_Range':invalid})
    pd.DataFrame(range_checks).to_csv(OUT/'plausibility_checks.csv',index=False)
    constant=[c for c in df.columns if df[c].nunique(dropna=False)<=1]
    near_constant=[]
    for c in df.columns:
        top=df[c].value_counts(normalize=True,dropna=False).iloc[0]
        if top>=.99 and df[c].nunique(dropna=False)>1: near_constant.append({'Column':c,'Top_Frequency':top})
    sparse=[c for c in df.columns if df[c].isna().mean()>=.90]
    # Correlations
    df.select_dtypes(include=np.number).corr().to_csv(OUT/'numeric_correlations.csv')
    target_corr=df.select_dtypes(include=np.number).corr()[TARGET].drop(TARGET).sort_values(key=abs,ascending=False)
    target_corr.rename('Correlation_with_Target').to_csv(OUT/'target_correlations.csv')

    # Explicit leakage decisions
    leakage_rows=[]
    for c in df.columns:
        if c==TARGET:
            dec='Target (excluded from predictors)'; reason='Outcome to predict; using it as a feature would be direct leakage.'
        elif c==ID_COL:
            dec='Remove'; reason='Unique patient identifier (12,000 unique values); no clinical meaning and may encourage memorization.'
        elif c in ['Length_of_Stay','ICU_Admission','Emergency_Admission']:
            dec='Retain with timing caveat'; reason='Known by discharge and potentially useful for discharge-time prediction; not valid for predictions made earlier in the stay.'
        elif c in ['Beta_Blocker','ACE_ARB','Diuretic','SGLT2_Inhibitor']:
            dec='Retain with definition caveat'; reason='Assumed to represent medication status available at discharge; data dictionary does not explicitly state timing.'
        else:
            dec='Retain'; reason='Clinical/demographic/history measurement plausibly available at or before discharge; no direct future outcome encoding apparent from name or values.'
        leakage_rows.append({'Column':c,'Decision':dec,'Reason':reason})
    pd.DataFrame(leakage_rows).to_csv(OUT/'leakage_audit.csv',index=False)

    X=df.drop(columns=[TARGET,ID_COL]); y=df[TARGET]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.20,random_state=RANDOM_STATE,stratify=y)
    cat_cols=X.select_dtypes(exclude=np.number).columns.tolist()
    num_cols=X.select_dtypes(include=np.number).columns.tolist()
    scaled_pre=ColumnTransformer([
      ('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),num_cols),
      ('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat_cols)
    ])
    tree_pre=ColumnTransformer([
      ('num',Pipeline([('imputer',SimpleImputer(strategy='median'))]),num_cols),
      ('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat_cols)
    ])
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE)
    scoring={'roc_auc':'roc_auc','f1':'f1','recall':'recall','precision':'precision','accuracy':'accuracy'}

    specs={
      'Logistic Regression': (Pipeline([('preprocessor',scaled_pre),('model',LogisticRegression(solver='liblinear',max_iter=2000,random_state=RANDOM_STATE))]), {'model__C':[.01,.1,1,10,100]}),
      'KNN': (Pipeline([('preprocessor',scaled_pre),('model',KNeighborsClassifier())]), {'model__n_neighbors':[3,5,7,9,11,15,21]}),
      'Decision Tree': (Pipeline([('preprocessor',tree_pre),('model',DecisionTreeClassifier(random_state=RANDOM_STATE))]), {'model__max_depth':[3,5,7,10,15,None], 'model__min_samples_leaf':[1,5,10,20], 'model__min_samples_split':[2,10]})
    }
    models={}; tuning_tables=[]; cv_summaries={}
    for name,(pipe,grid) in specs.items():
        gs=GridSearchCV(pipe,grid,scoring=scoring,refit='roc_auc',cv=cv,n_jobs=-1,return_train_score=True)
        gs.fit(X_train,y_train)
        models[name]=gs.best_estimator_
        res=pd.DataFrame(gs.cv_results_)
        keep=['params','mean_train_roc_auc','mean_test_roc_auc','std_test_roc_auc','mean_test_f1','mean_test_recall','mean_test_precision','mean_test_accuracy','rank_test_roc_auc']
        t=res[keep].copy(); t.insert(0,'Model',name); t['params']=t['params'].astype(str)
        tuning_tables.append(t.sort_values('rank_test_roc_auc'))
        cv_summaries[name]={'Best_Params':gs.best_params_,'Best_CV_ROC_AUC':gs.best_score_,
                            'CV_F1_at_Selected':float(res.loc[gs.best_index_,'mean_test_f1']),
                            'CV_Recall_at_Selected':float(res.loc[gs.best_index_,'mean_test_recall']),
                            'CV_Precision_at_Selected':float(res.loc[gs.best_index_,'mean_test_precision']),
                            'CV_Accuracy_at_Selected':float(res.loc[gs.best_index_,'mean_test_accuracy'])}
    tuning=pd.concat(tuning_tables,ignore_index=True)
    tuning.to_csv(OUT/'hyperparameter_results.csv',index=False)
    # Compact experiment views: best per C/k; best leaf/split within each depth
    lr=tuning[tuning.Model=='Logistic Regression'].copy(); lr['C']=lr.params.str.extract(r"'model__C': ([0-9.]+)").astype(float); lr.sort_values('C').to_csv(OUT/'logistic_c_experiment.csv',index=False)
    kn=tuning[tuning.Model=='KNN'].copy(); kn['k']=kn.params.str.extract(r"'model__n_neighbors': ([0-9]+)").astype(int); kn.sort_values('k').to_csv(OUT/'knn_k_experiment.csv',index=False)
    tr=tuning[tuning.Model=='Decision Tree'].copy(); tr['depth']=tr.params.str.extract(r"'model__max_depth': ([^,}]+)")[0].str.strip(); tr.sort_values('rank_test_roc_auc').groupby('depth',as_index=False).first().to_csv(OUT/'tree_depth_experiment.csv',index=False)

    rows=[]; curves=[]; confs={}; predictions={}
    for name,model in models.items():
        trm,_,_=metrics(model,X_train,y_train); tem,pred,prob=metrics(model,X_test,y_test)
        confs[name]=tem['Confusion_Matrix']
        predictions[name]={'pred':pred.tolist(),'prob':prob.tolist()}
        row={'Model':name}
        for k,v in trm.items():
            if k!='Confusion_Matrix': row['Train '+k]=v
        for k,v in tem.items():
            if k!='Confusion_Matrix': row['Test '+k]=v
        for k in ['Accuracy','Precision','Recall','F1','ROC-AUC']:
            row[k+' Gap']=trm[k]-tem[k]
        rows.append(row)
        fpr,tpr,thr=roc_curve(y_test,prob)
        curves.extend([{'Model':name,'FPR':a,'TPR':b,'Threshold':c} for a,b,c in zip(fpr,tpr,thr)])
    eval_df=pd.DataFrame(rows)
    # Reproducible, transparent heuristic diagnosis based on multiple gaps and absolute performance.
    diagnosis={}
    for _,r in eval_df.iterrows():
        material=max(r['Accuracy Gap'],r['F1 Gap'],r['ROC-AUC Gap'])
        if material>=.05 and r['Train ROC-AUC']>=.70:
            d='Evidence of overfitting'
        elif r['Train ROC-AUC']<.65 and r['Train F1']<.55 and abs(r['ROC-AUC Gap'])<.05:
            d='Evidence of underfitting / weak signal capture'
        else:
            d='Reasonable generalization'
        diagnosis[r.Model]=d
    eval_df['Fit Diagnosis']=eval_df.Model.map(diagnosis)
    eval_df.to_csv(OUT/'model_evaluation.csv',index=False)
    pd.DataFrame(curves).to_csv(OUT/'roc_curves.csv',index=False)
    with open(OUT/'confusion_matrices.json','w') as f: json.dump(py(confs),f,indent=2)

    # Class imbalance extension: selected Logistic Regression with class_weight balanced.
    best_c=models['Logistic Regression'].named_steps['model'].C
    bal=Pipeline([('preprocessor',scaled_pre),('model',LogisticRegression(solver='liblinear',C=best_c,max_iter=2000,class_weight='balanced',random_state=RANDOM_STATE))])
    bal_cv=cross_validate(bal,X_train,y_train,cv=cv,scoring=scoring,n_jobs=-1)
    bal.fit(X_train,y_train)
    base_test=eval_df.set_index('Model').loc['Logistic Regression']
    bal_train,_,_=metrics(bal,X_train,y_train); bal_test,_,_=metrics(bal,X_test,y_test)
    ext=[]
    for label,source in [('Baseline Logistic Regression',{k:base_test['Test '+k] for k in ['Accuracy','Precision','Recall','F1','ROC-AUC']}),('Class-weighted Logistic Regression',bal_test)]:
        ext.append({'Approach':label,**{k:source[k] for k in ['Accuracy','Precision','Recall','F1','ROC-AUC']}})
    pd.DataFrame(ext).to_csv(OUT/'imbalance_extension.csv',index=False)

    evidence={
      'provenance':{'dataset':str(DATA_PATH),'rows':len(df),'columns':df.shape[1],'grain':'one patient record per row','random_state':RANDOM_STATE,'test_size':.20,'split':'stratified','cv':'5-fold StratifiedKFold on training set','selection_metric':'mean CV ROC-AUC'},
      'inspection':{'target':TARGET,'target_encoding':{'0':'not readmitted within 30 days','1':'readmitted within 30 days'},'class_counts':counts.to_dict(),'class_percentages':(100*counts/len(df)).to_dict(),'missing_cells':int(df.isna().sum().sum()),'duplicate_rows':int(df.duplicated().sum()),'duplicate_ids':int(df[ID_COL].duplicated().sum()),'memory_bytes':int(df.memory_usage(deep=True).sum()),'numeric_columns':num_all,'categorical_columns':cat_all,'categorical_unique_values':categorical_uniques,'constant_columns':constant,'near_constant_columns':near_constant,'highly_sparse_columns':sparse,'range_violations':{x['Column']:x['Outside_Broad_Range'] for x in range_checks},'top_abs_target_correlations':target_corr.head(10).to_dict()},
      'split':{'train_rows':len(X_train),'test_rows':len(X_test),'train_class_counts':y_train.value_counts().sort_index().to_dict(),'test_class_counts':y_test.value_counts().sort_index().to_dict()},
      'features':{'excluded':[ID_COL,TARGET],'numerical':num_cols,'categorical':cat_cols},
      'cv_selection':cv_summaries,
      'evaluation':eval_df.set_index('Model').to_dict(orient='index'),
      'confusion_matrices':confs,
      'imbalance_extension':{'cv_mean':{k.replace('test_',''):float(np.mean(v)) for k,v in bal_cv.items() if k.startswith('test_')},'test':bal_test,'train':bal_train},
      'diagnosis_rule':'Overfitting if max(train-test Accuracy/F1/ROC-AUC gap) >= 0.05 and train ROC-AUC >= 0.70; underfitting if train ROC-AUC < 0.65, train F1 < 0.55, and |AUC gap| < 0.05; otherwise reasonable generalization. This heuristic supports, not replaces, metric-by-metric interpretation.'
    }
    with open(OUT/'evidence.json','w') as f: json.dump(py(evidence),f,indent=2)
    # Independent headline checks
    assert int((df[TARGET]==1).sum())==int(counts.loc[1])
    assert sum(y_test.value_counts())==2400
    assert all(abs(roc_auc_score(y_test,np.array(predictions[n]['prob']))-eval_df.set_index('Model').loc[n,'Test ROC-AUC'])<1e-12 for n in models)
    print(eval_df.to_string(index=False))
    print('\nCV selections:')
    print(json.dumps(py(cv_summaries),indent=2))
    print('\nImbalance extension:')
    print(pd.DataFrame(ext).to_string(index=False))
    print('\nAnalysis complete:',OUT)
    return evidence

if __name__=='__main__':
    main()
