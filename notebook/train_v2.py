"""PetFinder.my AI Fur Good — lag-risk model v2.

Upgrades over train_baseline.py (HGB, 28 feats, CV AUC 0.702):
 1) Text: handcrafted Description features (length/sentiment/keyword densities)
    + TF-IDF(1-2gram) -> LogisticRegression head + 48-d SVD components fed to GBMs.
 2) Feature engineering: age/fee/photo bins & thresholds, breed groups
    (mixed/domestic/name keywords), health-state combos, fee/quantity,
    type interactions, smoothed target+frequency encoding of
    Breed1/Breed2/State/pairs/combos (inner-OOF for train rows: no self-label).
 3) Ensemble: HistGB + LightGBM + XGBoost + CatBoost + TF-IDF-LR,
    weights chosen on OOF (reported alongside simple mean), Platt calibration.
Leakage controls: PetID/RescuerID excluded; every fold-fitted transform
(TF-IDF, SVD, TE, freq) is fit on the training fold only; early stopping uses
an inner split of the training fold, never the outer validation fold.
Validation: same 5-fold stratified CV (seed 42) as baseline.
Outputs: model/metrics.json (old vs new), model/test_lag_risk.csv,
         model/lag_risk_ensemble.pkl, model/oof_*.npy checkpoints.
Usage: .venv/bin/python notebook/train_v2.py [--ablation]
"""
import json, pickle, re, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             brier_score_loss, accuracy_score, cohen_kappa_score)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "model" / "oof_ckpt"; CKPT.mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(ROOT / "data/train/train.csv"); te = pd.read_csv(ROOT / "data/test/test.csv")
breed = pd.read_csv(ROOT / "data/BreedLabels.csv")
BNAME = dict(zip(breed.BreedID, breed.BreedName.str.lower()))
y = (tr.AdoptionSpeed >= 3).astype(int).values
y_ord = tr.AdoptionSpeed.values

POS = "friendly playful affectionate gentle sweet loving cute adorable calm smart intelligent loyal happy cheerful cuddly sociable obedient active healthy beautiful handsome pretty lovely wonderful amazing perfect good".split()
NEG = "sick injured blind disabled stray abandoned urgent surgery medical illness disease weak scared shy aggressive bite fearful homeless rescued rescue help need needs poor suffering wound infection paralyzed".split()
TRAINED = ["litter trained","toilet trained","potty trained","house trained","trained","vaccinated","neutered","spayed","dewormed","sterilised","sterilized"]
CONTACT = ["whatsapp","contact","call","pm me","message","phone","sms","wechat","interested please"]
HOME = ["indoor","outdoor","apartment","guard dog","watchdog","good with kids","good with children","good with dogs","good with cats","family"]
URGENCY = ["urgent","asap","immediately","as soon as possible","cannot keep","can't keep","moving","relocating","no space","no time"]

def kw(low, words):
    return sum(low.str.count(r"\b" + re.escape(w) + r"\b") for w in words)

def base_feats(df):
    d = pd.DataFrame(index=df.index)
    desc = df.Description.fillna(""); low = desc.str.lower(); name = df.Name.fillna("")
    for c in ["Type","Age","Gender","Color1","Color2","Color3","MaturitySize","FurLength",
              "Vaccinated","Dewormed","Sterilized","Health","Quantity","Fee","VideoAmt","PhotoAmt"]:
        d[c] = df[c].astype(float)
    d["age_log"] = np.log1p(df.Age); d["age_sq"] = np.sqrt(df.Age)
    d["age_bin"] = pd.cut(df.Age, [-1,1,2,3,5,8,12,24,60,1000], labels=False).astype(float)
    for t in [2,3,6,12,24,60]: d[f"age_ge{t}"] = (df.Age >= t).astype(int)
    d["is_young"] = (df.Age <= 3).astype(int); d["is_senior"] = (df.Age >= 84).astype(int)
    d["fee_log"] = np.log1p(df.Fee); d["fee_free"] = (df.Fee == 0).astype(int)
    d["fee_bin"] = pd.cut(df.Fee, [-1,0,50,100,200,500,10000], labels=False).astype(float)
    d["fee_per_qty"] = df.Fee / df.Quantity.clip(lower=1)
    d["has_photo"] = (df.PhotoAmt > 0).astype(int); d["photo_log"] = np.log1p(df.PhotoAmt)
    d["photo_bin"] = pd.cut(df.PhotoAmt, [-1,0,1,3,5,10,100], labels=False).astype(float)
    d["has_video"] = (df.VideoAmt > 0).astype(int)
    d["is_mixed_breed2"] = (df.Breed2 > 0).astype(int)
    d["breed1_mixed"] = (df.Breed1 == 307).astype(int)          # 307 = Mixed Breed
    d["breed_domestic"] = df.Breed1.isin([265,266]).astype(int) # domestic long/short hair
    bn = df.Breed1.map(BNAME).fillna("")
    d["breed_name_len"] = bn.str.len()
    for w in ["mixed","domestic","tabby","persian","siamese","retriever","poodle","terrier","spaniel","shepherd","husky"]:
        d[f"breed_{w}"] = bn.str.contains(w).astype(int)
    d["n_colors"] = (df[["Color1","Color2","Color3"]] > 0).sum(axis=1)
    d["is_black"] = (df.Color1 == 1).astype(int); d["is_white"] = (df.Color1 == 7).astype(int)
    med = df[["Vaccinated","Dewormed","Sterilized"]]
    d["med_yes"] = (med == 1).sum(axis=1); d["med_no"] = (med == 2).sum(axis=1); d["med_unknown"] = (med == 3).sum(axis=1)
    d["med_all_yes"] = (d.med_yes == 3).astype(int); d["health_good"] = (df.Health == 1).astype(int)
    d["sterilized_adult"] = ((df.Sterilized == 1) & (df.Age >= 6)).astype(int)
    d["qty_gt1"] = (df.Quantity > 1).astype(int); d["qty_log"] = np.log1p(df.Quantity)
    d["age_x_type"] = d.age_log * df.Type; d["fee_x_type"] = d.fee_log * df.Type
    d["photo_x_type"] = df.PhotoAmt * df.Type; d["age_x_ster"] = d.age_log * (df.Sterilized == 1)
    d["age_x_photo"] = d.age_log * d.has_photo; d["size_x_type"] = df.MaturitySize * df.Type
    d["has_name"] = (~name.str.strip().str.lower().isin(["","no name yet","unnamed","no name"])).astype(int)
    d["name_len"] = name.str.len(); d["name_words"] = name.str.split().str.len().fillna(0)
    words = desc.str.split().str.len().fillna(0)
    d["desc_len"] = desc.str.len(); d["desc_words"] = words; d["desc_log"] = np.log1p(d.desc_len)
    d["desc_sentences"] = desc.str.count(r"[.!?]+")
    d["avg_word_len"] = d.desc_len / (words + 1); d["words_per_sent"] = words / (d.desc_sentences + 1)
    d["exclaim"] = desc.str.count("!"); d["question"] = desc.str.count(r"\?")
    d["upper_ratio"] = desc.str.count(r"[A-Z]") / (d.desc_len + 1)
    d["digit_count"] = desc.str.count(r"\d"); d["has_digit"] = (d.digit_count > 0).astype(int)
    d["pos_kw"] = kw(low, POS); d["neg_kw"] = kw(low, NEG)
    d["sentiment"] = d.pos_kw - d.neg_kw; d["sentiment_ratio"] = (d.pos_kw + 1) / (d.neg_kw + 1)
    d["pos_density"] = d.pos_kw / (words + 1) * 100; d["neg_density"] = d.neg_kw / (words + 1) * 100
    d["trained_kw"] = kw(low, TRAINED); d["contact_kw"] = kw(low, CONTACT)
    d["home_kw"] = kw(low, HOME); d["urgency_kw"] = kw(low, URGENCY)
    d["has_contact"] = (d.contact_kw > 0).astype(int); d["has_urgency"] = (d.urgency_kw > 0).astype(int)
    d["free_kw"] = low.str.count(r"\bfree\b"); d["adoption_kw"] = low.str.count(r"adopt")
    d["first_person"] = kw(low, ["i","my","we","our"])
    d["desc_empty"] = (d.desc_len == 0).astype(int)
    return d.astype(float)

def raw_keys(df):
    r = pd.DataFrame(index=df.index)
    r["Breed1"] = df.Breed1; r["Breed2"] = df.Breed2; r["State"] = df.State
    r["BreedPair"] = df.Breed1.astype(str) + "_" + df.Breed2.astype(str)
    r["TypeBreed"] = df.Type.astype(str) + "_" + df.Breed1.astype(str)
    r["StateType"] = df.State.astype(str) + "_" + df.Type.astype(str)
    r["HealthCombo"] = (df.Vaccinated.astype(str) + df.Dewormed.astype(str)
                        + df.Sterilized.astype(str) + df.Health.astype(str))
    r["ColorCombo"] = df.Color1.astype(str) + "_" + df.Color2.astype(str) + "_" + df.Color3.astype(str)
    return r

TE_COLS = {"Breed1":20,"Breed2":20,"State":50,"BreedPair":10,"TypeBreed":20,
           "StateType":50,"HealthCombo":50,"ColorCombo":50}
CATS = ["Type","Gender","Color1","Color2","Color3","MaturitySize","FurLength","Vaccinated",
        "Dewormed","Sterilized","Health","age_bin","fee_bin","photo_bin"]
X0, RAW = base_feats(tr), raw_keys(tr)
X0_TE, RAW_TE = base_feats(te), raw_keys(te)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X0, y))

def add_te(X, raw_fit, y_fit, raw_apply):
    X = X.copy(); gm = y_fit.mean()
    for c, m in TE_COLS.items():
        agg = pd.Series(y_fit, index=raw_fit[c].values).groupby(level=0).agg(["mean","count"])
        smooth = (agg["mean"] * agg["count"] + gm * m) / (agg["count"] + m)
        freq = raw_fit[c].value_counts(normalize=True)
        X[c + "_te"] = raw_apply[c].map(smooth).fillna(gm).values
        X[c + "_freq"] = raw_apply[c].map(freq).fillna(0).values
    return X

def add_te_train_oof(X, raw_fit, y_fit):
    """TE for the fitting rows themselves via inner 5-fold (no self-label)."""
    X = X.copy()
    for c in TE_COLS: X[c + "_te"] = y_fit.mean(); X[c + "_freq"] = 0.0
    for ia, ib in StratifiedKFold(5, shuffle=True, random_state=7).split(X, y_fit):
        tmp = add_te(X.iloc[ib], raw_fit.iloc[ia], y_fit[ia], raw_fit.iloc[ib])
        for c in TE_COLS:
            X.iloc[ib, X.columns.get_loc(c + "_te")] = tmp[c + "_te"].values
            X.iloc[ib, X.columns.get_loc(c + "_freq")] = tmp[c + "_freq"].values
    return X

# ---------- TF-IDF head + SVD (fit per outer fold) ----------
def tfidf_fold(a, b):
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=3,
                          max_features=12000, sublinear_tf=True)
    Xa = vec.fit_transform(tr.Description.fillna("").iloc[a])
    Xb = vec.transform(tr.Description.fillna("").iloc[b])
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Xa, y[a])
    svd = TruncatedSVD(n_components=48, random_state=42)
    Za = svd.fit_transform(Xa); Zb = svd.transform(Xb)
    mu, sd = Za.mean(0), Za.std(0) + 1e-9
    return lr.predict_proba(Xb)[:,1], (Za - mu) / sd, (Zb - mu) / sd

def build_fold(a, b, svd_pair=None, use_te=True, use_svd=True):
    Xa, Xb = X0.iloc[a].copy(), X0.iloc[b].copy()
    if use_te:
        Xa = add_te_train_oof(Xa, RAW.iloc[a], y[a])
        Xb = add_te(Xb, RAW.iloc[a], y[a], RAW.iloc[b])
    if use_svd and svd_pair is not None:
        Za, Zb = svd_pair
        for j in range(Za.shape[1]):
            Xa[f"svd{j}"] = Za[:,j]; Xb[f"svd{j}"] = Zb[:,j]
    return Xa, Xb

def fit_predict(kind, Xa, ya, Xb, seed=42):
    cat_idx = [Xa.columns.get_loc(c) for c in CATS]
    if kind == "hgb":
        m = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=0.1, categorical_features=cat_idx,
            random_state=seed, early_stopping=True, validation_fraction=0.12)
        m.fit(Xa, ya); return m.predict_proba(Xb)[:,1], m
    # others: pick iterations on inner split, refit on full fold-train
    idx = np.arange(len(ya))
    itr, iva = train_test_split(idx, test_size=0.12, stratify=ya, random_state=1)
    if kind == "lgb":
        import lightgbm as lgb
        def mk(n): return lgb.LGBMClassifier(n_estimators=n, learning_rate=0.03, num_leaves=31,
            min_child_samples=30, subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=seed, verbose=-1)
        A, B = Xa.copy(), Xb.copy()
        for c in CATS: A[c] = A[c].astype(int).astype("category"); B[c] = B[c].astype(int).astype("category")
        m = mk(1200); m.fit(A.iloc[itr], ya[itr], eval_set=[(A.iloc[iva], ya[iva])],
                            callbacks=[lgb.early_stopping(80, verbose=False)])
        m2 = mk(max(50, int(m.best_iteration_ * 1.1))); m2.fit(A, ya)
        return m2.predict_proba(B)[:,1], m2
    if kind == "xgb":
        import xgboost as xgbm
        def mk(n, es=None): return xgbm.XGBClassifier(n_estimators=n, learning_rate=0.03, max_depth=5,
            min_child_weight=5, subsample=0.85, colsample_bytree=0.8, reg_lambda=2.0,
            random_state=seed, early_stopping_rounds=es, eval_metric="logloss",
            tree_method="hist", enable_categorical=True)
        A, B = Xa.copy(), Xb.copy()
        for c in CATS: A[c] = A[c].astype(int).astype("category"); B[c] = B[c].astype(int).astype("category")
        m = mk(1200, 80); m.fit(A.iloc[itr], ya[itr], eval_set=[(A.iloc[iva], ya[iva])], verbose=False)
        m2 = mk(max(50, int((m.best_iteration + 1) * 1.1))); m2.fit(A, ya, verbose=False)
        return m2.predict_proba(B)[:,1], m2
    if kind == "cat":
        from catboost import CatBoostClassifier
        def mk(n, es=None): return CatBoostClassifier(iterations=n, learning_rate=0.03, depth=6,
            l2_leaf_reg=3, random_seed=seed, verbose=False, cat_features=cat_idx,
            early_stopping_rounds=es, loss_function="Logloss")
        A, B = Xa.copy(), Xb.copy()
        for c in CATS: A[c] = A[c].astype(int); B[c] = B[c].astype(int)
        m = mk(1500, 100); m.fit(A.iloc[itr], ya[itr], eval_set=(A.iloc[iva], ya[iva]), use_best_model=True)
        m2 = mk(max(50, int((m.get_best_iteration() + 1) * 1.1))); m2.fit(A, ya)
        return m2.predict_proba(B)[:,1], m2
    raise ValueError(kind)

def run_oof(name, kind, svd_pairs, use_te=True, use_svd=True):
    f = CKPT / f"{name}.npy"
    if f.exists():
        oof = np.load(f); print(name, "cached", flush=True); return oof
    oof = np.zeros(len(tr))
    for i, (a, b) in enumerate(FOLDS):
        Xa, Xb = build_fold(a, b, svd_pairs[i] if svd_pairs else None, use_te, use_svd)
        oof[b], _ = fit_predict(kind, Xa, y[a], Xb)
        print(name, "fold", i, "auc", round(roc_auc_score(y[b], oof[b]), 4), flush=True)
    np.save(f, oof); return oof

def mtr(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    # ECE, 10 equal-width bins
    bins = np.linspace(0, 1, 11); ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p > lo) & (p <= hi)
        if m.sum(): ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"auc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p)),
            "logloss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)),
            "ece10": float(ece), "acc@0.5": float(accuracy_score(y, p > 0.5))}

def main():
    ablation = "--ablation" in sys.argv
    # TF-IDF OOF + SVD pairs (checkpointed)
    tf = CKPT / "tfidf_lr.npy"
    svd_pairs = []
    if tf.exists() and (CKPT / "svd_pairs.pkl").exists():
        tfidf_oof = np.load(tf); svd_pairs = pickle.load(open(CKPT / "svd_pairs.pkl", "rb"))
        print("tfidf cached", flush=True)
    else:
        tfidf_oof = np.zeros(len(tr))
        for i, (a, b) in enumerate(FOLDS):
            tfidf_oof[b], Za, Zb = tfidf_fold(a, b); svd_pairs.append((Za, Zb))
            print("tfidf fold", i, flush=True)
        np.save(tf, tfidf_oof); pickle.dump(svd_pairs, open(CKPT / "svd_pairs.pkl", "wb"))
    results = {"tfidf_lr": mtr(tfidf_oof)}
    print("tfidf_lr", {k: round(v,4) for k,v in results["tfidf_lr"].items()}, flush=True)

    if ablation:
        for name, kind, ute, usvd in [("hgb_note_nosvd","hgb",False,False),
                                      ("hgb_te_nosvd","hgb",True,False),
                                      ("hgb_te_svd","hgb",True,True)]:
            results[name] = mtr(run_oof(name, kind, svd_pairs, ute, usvd))
            print(name, {k: round(v,4) for k,v in results[name].items()}, flush=True)

    oofs = {}
    for kind in ["hgb", "lgb", "xgb", "cat"]:
        oofs[kind] = run_oof(f"{kind}_te_svd", kind, svd_pairs, True, True)
        results[kind] = mtr(oofs[kind])
        print(kind, {k: round(v,4) for k,v in results[kind].items()}, flush=True)
    oofs["tfidf_lr"] = tfidf_oof

    names = list(oofs); P = np.column_stack([oofs[n] for n in names])
    simple = P.mean(1); results["ensemble_simple_mean"] = mtr(simple)
    # OOF-optimal convex weights (coarse simplex search, deterministic)
    rng = np.random.default_rng(0); best_w, best_ll = None, 1e9
    cands = [np.ones(len(names))/len(names)] + [np.eye(len(names))[i] for i in range(len(names))]
    cands += list(rng.dirichlet(np.ones(len(names))*1.5, size=4000))
    for w in cands:
        ll = log_loss(y, np.clip(P @ w, 1e-6, 1-1e-6))
        if ll < best_ll: best_ll, best_w = ll, w
    ens = P @ best_w
    results["ensemble_weighted"] = mtr(ens)
    weights = {n: float(w) for n, w in zip(names, best_w)}
    print("weights", {k: round(v,3) for k,v in weights.items()}, flush=True)
    print("simple", {k: round(v,4) for k,v in results["ensemble_simple_mean"].items()})
    print("weighted", {k: round(v,4) for k,v in results["ensemble_weighted"].items()}, flush=True)

    # Platt calibration fitted on OOF (2 params; applied to test scores)
    eps = 1e-6; logit = np.log(np.clip(ens,eps,1-eps)/(1-np.clip(ens,eps,1-eps))).reshape(-1,1)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    results["ensemble_weighted_platt_oof"] = mtr(platt.predict_proba(logit)[:,1])
    print("platt(oof-fit)", {k: round(v,4) for k,v in results["ensemble_weighted_platt_oof"].items()})

    # slice metrics (fairness sanity): species + photo presence
    slices = {}
    for label, mask in [("dog", tr.Type==1), ("cat", tr.Type==2),
                        ("has_photo", tr.PhotoAmt>0), ("no_photo", tr.PhotoAmt==0)]:
        m = mask.values
        slices[label] = {"n": int(m.sum()), "pos_rate": float(y[m].mean()),
                         "auc": float(roc_auc_score(y[m], ens[m])),
                         "mean_pred": float(ens[m].mean())}
    print("slices", json.dumps(slices, indent=1))

    # ---- final models on full train, score test ----
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=3, max_features=12000, sublinear_tf=True)
    Xall_tfidf = vec.fit_transform(tr.Description.fillna("")); Xte_tfidf = vec.transform(te.Description.fillna(""))
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Xall_tfidf, y)
    svd = TruncatedSVD(n_components=48, random_state=42)
    Za = svd.fit_transform(Xall_tfidf); Zb = svd.transform(Xte_tfidf)
    mu, sd = Za.mean(0), Za.std(0) + 1e-9
    Xa = add_te_train_oof(X0.copy(), RAW, y)
    Xb = add_te(X0_TE.copy(), RAW, y, RAW_TE)
    for j in range(48):
        Xa[f"svd{j}"] = ((Za-mu)/sd)[:,j]; Xb[f"svd{j}"] = ((Zb-mu)/sd)[:,j]
    test_pred = {}
    fitted = {}
    for kind in ["hgb","lgb","xgb","cat"]:
        test_pred[kind], fitted[kind] = fit_predict(kind, Xa, y, Xb)
        print("final", kind, "test mean", round(float(test_pred[kind].mean()),4), flush=True)
    test_pred["tfidf_lr"] = lr.predict_proba(Xte_tfidf)[:,1]
    Pt = np.column_stack([test_pred[n] for n in names])
    ens_te = Pt @ best_w
    logit_te = np.log(np.clip(ens_te,eps,1-eps)/(1-np.clip(ens_te,eps,1-eps))).reshape(-1,1)
    ens_te_cal = platt.predict_proba(logit_te)[:,1]

    out = te[["PetID","Type","Name","Age","Gender","Fee","PhotoAmt","State"]].copy()
    out["lag_risk"] = ens_te_cal; out["lag_risk_raw"] = ens_te
    for n in names: out[f"pred_{n}"] = test_pred[n]
    out.sort_values("lag_risk", ascending=False).to_csv(ROOT/"model/test_lag_risk.csv", index=False)
    print(out.sort_values("lag_risk", ascending=False).head(10).to_string())
    print("test lag_risk mean", float(ens_te_cal.mean()), "max", float(ens_te_cal.max()))

    with open(ROOT/"model/lag_risk_ensemble.pkl","wb") as fh:
        pickle.dump({"models": fitted, "tfidf_vec": vec, "tfidf_lr": lr, "svd": svd,
                     "svd_mu": mu, "svd_sd": sd, "weights": weights, "platt": platt,
                     "features": list(Xa.columns), "cats": CATS}, fh)

    old = json.load(open(ROOT/"model/metrics.json"))
    baseline = old.get("baseline_v1", old.get("metrics", {}))
    metrics = {
        "task": "binary lag risk AdoptionSpeed>=3 (31+ days or not adopted)",
        "pos_rate": float(y.mean()), "n_train": int(len(tr)), "n_test": int(len(te)),
        "validation": "5-fold stratified CV seed42 (same folds as baseline); fold-fitted TF-IDF/SVD/TE; inner-split early stopping",
        "baseline_v1": baseline,
        "v2_models_cv5": results,
        "v2_ensemble_weights": weights,
        "v2_slices": slices,
        "test_score_summary": {"mean": float(ens_te_cal.mean()), "max": float(ens_te_cal.max()),
                               "frac_ge_0.7": float((ens_te_cal>=0.7).mean())},
        "notes": ["PetID/RescuerID excluded (leakage).",
                  "Platt calibration fitted on OOF ensemble (2 params); its OOF logloss is mildly optimistic, AUC unchanged.",
                  "Ensemble weights chosen on OOF logloss; simple-mean metrics reported alongside for honesty.",
                  "No image model yet: full image pack >223MB for first 8200 files; deferred to GPU-kernel stage."],
    }
    json.dump(metrics, open(ROOT/"model/metrics.json","w"), indent=1)
    print(json.dumps({k: results[k] for k in results}, indent=1))

if __name__ == "__main__":
    main()
