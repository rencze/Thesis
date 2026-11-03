#!/usr/bin/env python3
"""Reproduce the SVM Classifier and Multinomial Naive Bayes on the supplied, unchanged synthetic CSV.
Usage from Machine-Learning/: python train_models.py
Uses dataset split assignments. Model selection and synthetic test caveats documented in README.
"""
from pathlib import Path
import csv, json, hashlib, platform, sys
import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn import __version__ as sklearn_version
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'dataset'/'Barangay_Complaint_Dataset.csv'
LABELS=['Valid','Suspicious','Spam']
COLORS={'SVM Classifier':'#2166AC','Multinomial Naive Bayes':'#B2182B'}
for p in ['models','results','figures','reports']: (ROOT/p).mkdir(exist_ok=True)

def save_fig(filename):
    plt.tight_layout();plt.savefig(ROOT/'figures'/filename,dpi=300,bbox_inches='tight');plt.close()

def matrix_figure(model,y,pred):
    cm=confusion_matrix(y,pred,labels=LABELS)
    fig,ax=plt.subplots(figsize=(6,5))
    ax.imshow(cm,cmap='Blues' if model=='SVM Classifier' else 'Reds')
    for i in range(3):
        for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='black',fontsize=12)
    ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS)
    ax.set_xlabel('Predicted label');ax.set_ylabel('Actual label');ax.set_title(model+' — held-out synthetic test')
    save_fig('confusion_matrix_'+('svm' if model=='SVM Classifier' else 'naive_bayes')+'.png')
    return cm.tolist()

def bar_fig(series,title,ylabel,file,color):
    ax=plt.figure(figsize=(8,4.5)).gca()
    ax.bar(series.index.astype(str),series.values,color=color)
    ax.set(title=title,ylabel=ylabel)
    ax.tick_params(axis='x',labelrotation=15)
    save_fig(file)

def main():
    data=pd.read_csv(DATA,encoding='utf-8-sig').fillna({'complaint_text':''})
    if len(data)!=24000:raise ValueError(f'Expected 24000 rows, got {len(data)}')
    if set(data['split'])!={'train','validation','test'}:raise ValueError('Unexpected split labels')
    if data['complaint_id'].duplicated().any():raise ValueError('Duplicate complaint IDs')
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        if set(data.loc[data.split==a,'scenario_group_id']) & set(data.loc[data.split==b,'scenario_group_id']):
            raise ValueError('Scenario-group-ID overlap between '+a+' and '+b)
    tr=data[data.split=='train']; va=data[data.split=='validation']; te=data[data.split=='test']
    assert (len(tr),len(va),len(te))==(19200,2400,2400)
    print('Read:',len(data),'records; split train/val/test:',len(tr),len(va),len(te),flush=True)
    # Keep the exact previously documented selected TF-IDF settings and classifiers.
    vec=TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=2,max_features=65000,sublinear_tf=True)
    xtr=vec.fit_transform(tr.complaint_text.astype(str)); xva=vec.transform(va.complaint_text.astype(str)); xte=vec.transform(te.complaint_text.astype(str))
    models={
        'SVM Classifier':LinearSVC(C=0.3,class_weight='balanced',max_iter=5000,random_state=1961303),
        'Multinomial Naive Bayes':MultinomialNB(alpha=1.0)
    }
    rows=[];details=[];predrows=pd.DataFrame({'complaint_id':te.complaint_id.to_numpy(), 'actual_label':te.label.to_numpy(), 'language_group':te.language_group.to_numpy(),'scenario_group_id':te.scenario_group_id.to_numpy()})
    language_rows=[];cmaps={}
    for name,model in models.items():
        print('Fitting',name,flush=True);model.fit(xtr,tr.label)
        filename='svm_classifier.joblib' if name=='SVM Classifier' else 'multinomial_naive_bayes.joblib'
        joblib.dump({'vectorizer':vec,'model':model,'labels':LABELS,'name':name,'training_dataset_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest()},ROOT/'models'/filename,compress=3)
        for split,frame,xx in [('train',tr,xtr),('validation',va,xva),('test',te,xte)]:
            pred=model.predict(xx)
            pr,rc,ff,sp=precision_recall_fscore_support(frame.label,pred,labels=LABELS,zero_division=0)
            rows.append({'model':name,'partition':split,'n':len(frame),'accuracy':accuracy_score(frame.label,pred),'macro_f1':f1_score(frame.label,pred,labels=LABELS,average='macro',zero_division=0),'weighted_f1':f1_score(frame.label,pred,average='weighted',zero_division=0),'macro_precision':float(pr.mean()),'macro_recall':float(rc.mean())})
            for idx,label in enumerate(LABELS): details.append({'model':name,'partition':split,'class':label,'precision':pr[idx],'recall':rc[idx],'f1':ff[idx],'support':sp[idx]})
            if split=='test':
                col='svm_prediction' if name=='SVM Classifier' else 'naive_bayes_prediction'
                predrows[col]=pred
                cmaps[name]=matrix_figure(name,frame.label,pred)
                for lang,part in frame.groupby('language_group'):
                    subset=part.index; lp=model.predict(xx[frame.index.get_indexer(subset)])
                    language_rows.append({'model':name,'language_group':lang,'n':len(part),'macro_f1':f1_score(part.label,lp,labels=LABELS,average='macro',zero_division=0)})
    m=pd.DataFrame(rows)
    m.to_csv(ROOT/'results'/'performance_train_validation_test.csv',index=False)
    pd.DataFrame(details).to_csv(ROOT/'results'/'per_class_metrics.csv',index=False)
    predrows.to_csv(ROOT/'results'/'test_predictions.csv',index=False)
    pd.DataFrame(language_rows).to_csv(ROOT/'results'/'language_group_test_macro_f1.csv',index=False)
    # Paired exact McNemar's test on test predictions; dependent synthetic samples limit inference.
    y=predrows.actual_label; sm=predrows.svm_prediction==y; nm=predrows.naive_bayes_prediction==y
    b=int((sm&~nm).sum()); c=int((~sm&nm).sum())
    pval=float(binomtest(min(b,c),b+c,0.5,alternative='two-sided').pvalue)
    pd.DataFrame([{'comparison':'SVM Classifier vs Multinomial Naive Bayes','svm_only_correct':b,'nb_only_correct':c,'discordant_total':b+c,'mcnemar_exact_p_value':pval}]).to_csv(ROOT/'results'/'mcnemar_exact.csv',index=False)
    # EDA and plots
    bar_fig(data.label.value_counts().reindex(LABELS),'Dataset classification distribution','Records','01_class_distribution.png','#2166AC')
    bar_fig(data.language_group.value_counts().sort_index(),'Dataset language distribution','Records','02_language_distribution.png','#4D9221')
    bar_fig(data.split.value_counts().reindex(['train','validation','test']),'Dataset split sizes','Records','03_split_sizes.png','#64748b')
    vals=m.pivot(index='partition',columns='model',values='macro_f1').reindex(['train','validation','test'])
    fig,ax=plt.subplots(figsize=(8,4.7)); xx=np.arange(3)
    ax.bar(xx-.2,vals['SVM Classifier']*100,width=.4,color=COLORS['SVM Classifier'],label='SVM Classifier')
    ax.bar(xx+.2,vals['Multinomial Naive Bayes']*100,width=.4,color=COLORS['Multinomial Naive Bayes'],label='Multinomial Naive Bayes')
    ax.set_xticks(xx,['Training','Validation','Testing']);ax.set_ylim(0,110);ax.set(ylabel='Macro-F1 (%)',title='SVM Classifier vs Multinomial Naive Bayes');ax.legend()
    save_fig('04_model_performance_comparison.png')
    pc=pd.DataFrame(details);pc=pc[pc.partition=='test']
    fig,ax=plt.subplots(figsize=(8,4.7));xx=np.arange(3)
    for off,name in [(-.2,'SVM Classifier'),(.2,'Multinomial Naive Bayes')]:
        subset=pc[pc.model==name].set_index('class').reindex(LABELS)
        ax.bar(xx+off,subset.recall*100,width=.4,label=name,color=COLORS[name])
    ax.set_xticks(xx,LABELS);ax.set_ylim(0,110);ax.set(ylabel='Recall (%)',title='Held-out synthetic test recall by class');ax.legend()
    save_fig('05_test_class_recall.png')
    group=pd.DataFrame(language_rows)
    langp=group.pivot(index='language_group',columns='model',values='macro_f1').sort_index()
    fig,ax=plt.subplots(figsize=(9,4.7)); xx=np.arange(len(langp))
    ax.bar(xx-.2,langp['SVM Classifier']*100,width=.4,label='SVM Classifier',color=COLORS['SVM Classifier'])
    ax.bar(xx+.2,langp['Multinomial Naive Bayes']*100,width=.4,label='Multinomial Naive Bayes',color=COLORS['Multinomial Naive Bayes'])
    ax.set_xticks(xx,langp.index,rotation=15);ax.set_ylim(0,110);ax.set(ylabel='Macro-F1 (%)',title='Held-out synthetic test: language-group performance');ax.legend()
    save_fig('06_language_group_performance.png')
    import sklearn
    report={'dataset_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'dataset_records':len(data),'class_counts':data.label.value_counts().to_dict(), 'language_counts':data.language_group.value_counts().to_dict(),'split_counts':data.split.value_counts().to_dict(),'performance':rows,'confusion_matrices':cmaps,'mcnemar_exact':{'svm_only_correct':b,'nb_only_correct':c,'p':pval},'environment':{'python':sys.version.split()[0],'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__,'platform':platform.platform()}}
    (ROOT/'results'/'experiment_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    svm_test=float(m[(m.model=='SVM Classifier')&(m.partition=='test')].macro_f1.iloc[0])*100
    nb_test=float(m[(m.model=='Multinomial Naive Bayes')&(m.partition=='test')].macro_f1.iloc[0])*100
    (ROOT/'reports'/'RESULTS_SUMMARY.md').write_text(f"""# Reproduced two-model experiment\n\n- Input: 24,000 synthetic narratives (19,200 train / 2,400 validation / 2,400 test).\n- SVM Classifier: **{svm_test:.2f}%** test Macro-F1.\n- Multinomial Naive Bayes: **{nb_test:.2f}%** test Macro-F1.\n- Exact McNemar p-value: {pval:.6g} (row-level independence may not hold because of synthetic scenario families).\n- The test is separated by `scenario_group_id`; broader scenario family IDs are also disjoint in the recorded CSV.\n- Training and test metrics describe this synthetic dataset only.\n- Four language labels are researcher-assigned and have not been independently verified by fluent human reviewers.\n- These scores measure a controlled synthetic benchmark, **not** authentic resident complaint accuracy.\n- See `results/` for full tables, predictions, confusion matrices and metrics.\n- No third comparison model was trained or included.\n""",encoding='utf-8')
    print('Done. Test Macro-F1: SVM',round(svm_test,4),'NB',round(nb_test,4),'p',pval,flush=True)

if __name__=='__main__':main()
