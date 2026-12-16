"""PetFinder AI Fur Good - lag-risk baseline. Reproducible, no leakage features."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.inspection import permutation_importance
import pickle
ROOT=Path(__file__).resolve().parents[1]
tr=pd.read_csv(ROOT/"data/train/train.csv"); te=pd.read_csv(ROOT/"data/test/test.csv")
print("train",tr.shape,"test",te.shape)
print("AdoptionSpeed dist:\n",tr.AdoptionSpeed.value_counts(normalize=True).sort_index().round(4).to_dict())
print("Type(1=dog,2=cat)",tr.Type.value_counts(normalize=True).round(4).to_dict())
print("missing train:\n",tr.isna().mean()[tr.isna().mean()>0].round(4).to_dict())
print("desc len median",tr.Description.fillna("").str.len().median(),"PhotoAmt mean",tr.PhotoAmt.mean(),"Fee median",tr.Fee.median(),"Age median",tr.Age.median())
print("RescuerID nunique",tr.RescuerID.nunique(),"overlap test",len(set(tr.RescuerID)&set(te.RescuerID)),"/",te.RescuerID.nunique())
print("speed>=3 rate by Type",tr.groupby("Type").apply(lambda d:(d.AdoptionSpeed>=3).mean(),include_groups=False).round(4).to_dict())
print("speed>=3 rate PhotoAmt=0 vs >0",tr.groupby(tr.PhotoAmt>0).apply(lambda d:(d.AdoptionSpeed>=3).mean(),include_groups=False).round(4).to_dict())

def feats(df):
    d=pd.DataFrame(index=df.index)
    for c in ["Type","Age","Breed1","Breed2","Gender","Color1","Color2","Color3","MaturitySize","FurLength","Vaccinated","Dewormed","Sterilized","Health","Quantity","Fee","State","VideoAmt","PhotoAmt"]:
        d[c]=df[c]
    desc=df.Description.fillna("")
    d["desc_len"]=desc.str.len(); d["desc_words"]=desc.str.split().str.len().fillna(0)
    d["has_name"]=(df.Name.fillna("").str.strip().str.lower().isin(["","no name yet","unnamed"])==False).astype(int)
    d["name_len"]=df.Name.fillna("").str.len()
    d["is_mixed"]=(df.Breed2>0).astype(int); d["n_colors"]=((df[["Color1","Color2","Color3"]]>0).sum(axis=1))
    d["fee_free"]=(df.Fee==0).astype(int); d["age_young"]=(df.Age<=3).astype(int)
    d["medical_done"]=((df.Vaccinated==1).astype(int)+(df.Dewormed==1).astype(int)+(df.Sterilized==1).astype(int))
    return d
X=feats(tr); y_bin=(tr.AdoptionSpeed>=3).astype(int); y_ord=tr.AdoptionSpeed
cat=["Type","Gender","Color1","Color2","Color3","MaturitySize","FurLength","Vaccinated","Dewormed","Sterilized","Health"]
for c in ["Breed1","Breed2","State"]:
    freq=tr[c].value_counts(normalize=True)
    X[c+"_freq"]=X[c].map(freq).fillna(0); X=X.drop(columns=[c])
cat_idx=[X.columns.get_loc(c) for c in cat]
# encode cats as codes for HGB categorical support
X=X.copy()
for c in cat: X[c]=X[c].astype("category").cat.codes
X=X.astype(float)
def mk(): return HistGradientBoostingClassifier(max_iter=180,learning_rate=0.07,max_depth=None,min_samples_leaf=20,l2_regularization=0.1,categorical_features=cat_idx,random_state=42)
cv=StratifiedKFold(5,shuffle=True,random_state=42)
p=np.zeros(len(X))
for i,(a,b) in enumerate(cv.split(X,y_bin)):
    p[b]=mk().fit(X.iloc[a],y_bin.iloc[a]).predict_proba(X.iloc[b])[:,1]; print("fold",i,"done",flush=True)
metrics={"task":"binary lag risk AdoptionSpeed>=3 (31+ days or not adopted)","pos_rate":float(y_bin.mean()),
 "cv5_auc":float(roc_auc_score(y_bin,p)),"cv5_ap":float(average_precision_score(y_bin,p)),
 "cv5_logloss":float(log_loss(y_bin,p)),"cv5_acc@0.5":float(accuracy_score(y_bin,p>0.5)),
 "majority_acc":float(1-y_bin.mean())}
p5=np.zeros(len(X),dtype=int)
for i,(a,b) in enumerate(cv.split(X,y_ord)):
    p5[b]=mk().fit(X.iloc[a],y_ord.iloc[a]).predict(X.iloc[b]); print("ord fold",i,"done",flush=True)
metrics["cv5_qwk_5class"]=float(cohen_kappa_score(y_ord,p5,weights="quadratic"))
metrics["cv5_acc_5class"]=float(accuracy_score(y_ord,p5))
print(json.dumps(metrics,indent=1))
# holdout permutation importance
Xtr,Xva,ytr,yva=train_test_split(X,y_bin,test_size=0.2,stratify=y_bin,random_state=42)
m=mk().fit(Xtr,ytr); pv=m.predict_proba(Xva)[:,1]
print("holdout auc",roc_auc_score(yva,pv))
imp=permutation_importance(m,Xva,yva,n_repeats=5,random_state=42,scoring="roc_auc")
order=np.argsort(-imp.importances_mean)
fi=[{"feature":X.columns[i],"auc_drop":float(imp.importances_mean[i])} for i in order]
print(fi[:12])
final=mk().fit(X,y_bin)
(ROOT/"model").mkdir(exist_ok=True)
with open(ROOT/"model/lag_risk_hgb.pkl","wb") as f: pickle.dump({"model":final,"features":list(X.columns),"cat":cat},f)
json.dump({"metrics":metrics,"feature_importance":fi,"holdout_auc":float(roc_auc_score(yva,pv))},open(ROOT/"model/metrics.json","w"),indent=1)
# score test set for app demo pool (top lag-risk pets)
Xt=feats(te)
for c in ["Breed1","Breed2","State"]:
    freq=tr[c].value_counts(normalize=True); Xt[c+"_freq"]=Xt[c].map(freq).fillna(0); Xt=Xt.drop(columns=[c])
for c in cat:
    cats=pd.CategoricalDtype(categories=sorted(tr[c].dropna().unique()))
    Xt[c]=te[c].astype(cats).cat.codes
Xt=Xt.astype(float)
te_out=te[["PetID","Type","Name","Age","Gender","Fee","PhotoAmt","State"]].copy()
te_out["lag_risk"]=final.predict_proba(Xt[X.columns])[:,1]
te_out.sort_values("lag_risk",ascending=False).to_csv(ROOT/"model/test_lag_risk.csv",index=False)
print(te_out.sort_values("lag_risk",ascending=False).head(10).to_string())
