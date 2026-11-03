"""Training-only grouped sensitivity check. Does not choose a new test model."""
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
root=Path(__file__).resolve().parent
data=pd.read_csv(root/'dataset/Barangay_Complaint_Dataset.csv')
train=data.loc[data.split.eq('train')].reset_index(drop=True)
rows=[]
for fold,(fit,hold) in enumerate(GroupKFold(3).split(train,groups=train.scenario_family),1):
    v=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=65000,sublinear_tf=True)
    x=v.fit_transform(train.complaint_text.iloc[fit])
    z=v.transform(train.complaint_text.iloc[hold])
    for family,values in [('SVM',[0.1,0.3,1.0]),('NB',[0.1,0.5,1.0])]:
        for value in values:
            m=LinearSVC(C=value,class_weight='balanced',max_iter=5000,random_state=1961303) if family=='SVM' else MultinomialNB(alpha=value)
            pred=m.fit(x,train.label.iloc[fit]).predict(z)
            rows.append((family,value,fold,len(hold),f1_score(train.label.iloc[hold],pred,average='macro')))
out=root/'results';out.mkdir(exist_ok=True)
pd.DataFrame(rows,columns=['model','parameter','fold','n','macro_f1']).to_csv(out/'training_grid.csv',index=False)
