"""Small installation check. Fits a demo on training rows only."""
from pathlib import Path
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
frame=pd.read_csv(Path(__file__).resolve().parent/'dataset/Barangay_Complaint_Dataset.csv')
sample=frame[frame.split.eq('train')].groupby('label').head(30)
model=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LinearSVC(C=.3,random_state=1961303))
model.fit(sample.complaint_text,sample.label)
print('Installation check passed:',len(sample),'training examples;',len(model.classes_),'classes.')
