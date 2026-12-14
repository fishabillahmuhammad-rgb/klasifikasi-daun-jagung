import pandas as pd, numpy as np, json
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix, f1_score)

d = pd.read_csv("hasil_fitur.csv")
FEATS = [c for c in d.columns if c not in ("nama_file","sumber","kelas","split","fold")]
tr = d[d.split=="Latih"].reset_index(drop=True); va = d[d.split=="Validasi"]; te = d[d.split=="Uji"]
labels = ["Karat","Bercak","Sehat"]
Xtr, ytr = tr[FEATS], tr.kelas; Xte, yte = te[FEATS], te.kelas
cv = StratifiedKFold(5, shuffle=True, random_state=42)
res = {}
models = {
 "SVM": (Pipeline([("sc",StandardScaler()),("m",SVC(probability=True,random_state=42))]),
         {"m__C":[0.1,1,10,100],"m__gamma":["scale",0.01,0.1],"m__kernel":["rbf"]}),
 "RF": (Pipeline([("m",RandomForestClassifier(random_state=42,n_jobs=-1))]),
        {"m__n_estimators":[100,300],"m__max_depth":[None,10,20],"m__min_samples_leaf":[1,3]}),
}
best = {}
for name,(pipe,grid) in models.items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1).fit(Xtr,ytr)
    # skor CV per fold untuk parameter terbaik
    folds = cross_val_predict  # not used
    from sklearn.model_selection import cross_val_score
    sc = cross_val_score(gs.best_estimator_, Xtr, ytr, cv=cv, scoring="f1_macro")
    pred = gs.best_estimator_.predict(Xte)
    p,r,f,_ = precision_recall_fscore_support(yte,pred,labels=labels,average=None,zero_division=0)
    pm,rm,fm,_ = precision_recall_fscore_support(yte,pred,labels=labels,average="macro",zero_division=0)
    # validasi
    pv = gs.best_estimator_.predict(va[FEATS])
    res[name] = dict(best_params=gs.best_params_, cv_f1_mean=float(sc.mean()), cv_f1_sd=float(sc.std(ddof=1)),
        acc=float(accuracy_score(yte,pred)), prec=float(pm), rec=float(rm), f1=float(fm),
        per_class={l:dict(p=float(a),r=float(b),f=float(c)) for l,a,b,c in zip(labels,p,r,f)},
        cm=confusion_matrix(yte,pred,labels=labels).tolist(), val_acc=float(accuracy_score(va.kelas,pv)),
        val_f1=float(f1_score(va.kelas,pv,average="macro")))
    best[name] = gs.best_estimator_
    if name=="RF":
        imp = pd.Series(gs.best_estimator_.named_steps["m"].feature_importances_, index=FEATS).sort_values(ascending=False)
        res[name]["top_features"] = imp.head(6).round(3).to_dict()
print(json.dumps(res, indent=1))
import joblib; joblib.dump(best, "best_models.joblib")
json.dump(res, open("hasil_model.json","w"), indent=1)
