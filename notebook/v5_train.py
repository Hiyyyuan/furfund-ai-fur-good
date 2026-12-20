"""FurFund v5 experiment (private): ResNet50 multi-photo (<=3) mean-pool + aggregates, 3-seed GBMs. See build_v5.py."""
import json, os, re, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             brier_score_loss, accuracy_score)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def find_file(name, prefer=""):
    known = {
        "train.csv": "competitions/*/petfinder-adoption-prediction/train/train.csv",
        "test.csv": "competitions/*/petfinder-adoption-prediction/test/test.csv",
        "BreedLabels.csv": "competitions/*/petfinder-adoption-prediction/BreedLabels.csv",
    }
    if name in known and Path("/kaggle/input").exists():
        hits = list(Path("/kaggle/input").glob(known[name]))
        if hits:
            return hits[0]
    roots = [Path("/kaggle/input"), Path("../../data"), Path("../data"), Path("data")]
    hits = []
    for r in roots:
        if r.exists():
            hits += [p for p in r.rglob(name) if "sample" not in p.name]
    if not hits:
        raise FileNotFoundError(name)
    hits.sort(key=lambda p: (prefer not in str(p), len(str(p))))
    return hits[0]

train_path = find_file("train.csv", "petfinder-adoption-prediction/train")
test_path = find_file("test.csv", "petfinder-adoption-prediction/test")
breed_path = find_file("BreedLabels.csv")
log("train:", train_path); log("test:", test_path)
tr = pd.read_csv(train_path); te = pd.read_csv(test_path)
breed = pd.read_csv(breed_path)
BNAME = dict(zip(breed.BreedID, breed.BreedName.str.lower()))
y = (tr.AdoptionSpeed >= 3).astype(int).values
log("train", tr.shape, "test", te.shape, "pos rate", round(float(y.mean()), 4))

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


# ---------------- first-photo discovery ----------------
def find_image_dir(kind):
    """kind: 'train' or 'test'. Return dir holding {PetID}-1.jpg files."""
    fast = [Path("/kaggle/input")]
    cands = []
    for r in fast:
        if r.exists():
            cands += list(r.glob(f"competitions/*/petfinder-adoption-prediction/{kind}_images"))
            cands += list(r.glob(f"*/petfinder-adoption-prediction/{kind}_images"))
            cands += list(r.glob(f"*/{kind}_images"))
    cands = [c for c in cands if c.is_dir()]
    if cands:
        best = max(cands, key=lambda c: sum(1 for _ in c.glob("*.jpg")))
        log("image dir (fast path)", best)
        return best
    roots = [Path("/kaggle/input"), Path("../../data"), Path("../data"), Path("data")]
    for r in roots:
        if r.exists():
            cands += [p for p in r.rglob(f"{kind}_images") if p.is_dir()]
            cands += [p for p in r.rglob("sample_images") if p.is_dir()]
    best, best_n = None, -1
    for c in cands:
        n = sum(1 for _ in c.glob("*.jpg"))
        log("image dir candidate", c, "jpg count", n)
        if kind in str(c) and n > best_n:
            best, best_n = c, n
    if best is None and cands:  # local smoke fallback only
        best = max(cands, key=lambda c: sum(1 for _ in c.glob("*.jpg")))
    return best

def first_photo_map(img_dir, pet_ids):
    out = {}
    if img_dir is None:
        return out
    for pid in pet_ids:
        p = img_dir / f"{pid}-1.jpg"
        if p.exists():
            out[pid] = p
    return out

train_img_dir = find_image_dir("train")
test_img_dir = find_image_dir("test")
tr_photos = first_photo_map(train_img_dir, tr.PetID)
te_photos = first_photo_map(test_img_dir, te.PetID)

def multi_photo_map(img_dir, pet_ids, k=3):
    out = {}
    if img_dir is None:
        return out
    for pid in pet_ids:
        ps = [img_dir / f"{pid}-{j}.jpg" for j in range(1, k + 1)]
        ps = [p for p in ps if p.exists()]
        if ps:
            out[pid] = ps
    return out

tr_multi = multi_photo_map(train_img_dir, tr.PetID)
te_multi = multi_photo_map(test_img_dir, te.PetID)
log("multi-photo pets train", len(tr_multi), "photos", sum(len(v) for v in tr_multi.values()),
    "test", len(te_multi), "photos", sum(len(v) for v in te_multi.values()))
log("first-photo coverage train", len(tr_photos), "/", len(tr),
    "test", len(te_photos), "/", len(te))

# ---------------- handcrafted photo-quality stats ----------------
from PIL import Image
STAT_COLS = ["img_w", "img_h", "img_aspect", "img_logpx", "img_kb",
             "img_bright", "img_contrast", "img_sat", "img_colorful",
             "img_sharp", "img_edge", "img_center_diff", "img_dark_frac",
             "img_bright_frac", "img_r", "img_g", "img_b"]

def photo_stats(path):
    try:
        kb = path.stat().st_size / 1024.0
        with Image.open(path) as im:
            w, h = im.size
            small = im.convert("RGB").resize((96, 96))
        a = np.asarray(small, dtype=np.float64) / 255.0
        gray = a.mean(axis=2)
        mx, mn = a.max(axis=2), a.min(axis=2)
        rg = a[:, :, 0] - a[:, :, 1]
        yb = 0.5 * (a[:, :, 0] + a[:, :, 1]) - a[:, :, 2]
        colorful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
        lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
               + gray[1:-1, :-2] + gray[1:-1, 2:])
        gx = np.abs(np.diff(gray, axis=1)).mean()
        gy = np.abs(np.diff(gray, axis=0)).mean()
        c = gray[24:72, 24:72].mean()
        border = np.concatenate([gray[:12].ravel(), gray[-12:].ravel(),
                                 gray[:, :12].ravel(), gray[:, -12:].ravel()]).mean()
        return [w, h, w / max(h, 1), np.log10(max(w * h, 1)), kb,
                gray.mean(), gray.std(), ((mx - mn) / np.maximum(mx, 1e-6)).mean(),
                colorful, lap.var(), gx + gy, c - border,
                (gray < 0.15).mean(), (gray > 0.85).mean(),
                a[:, :, 0].mean(), a[:, :, 1].mean(), a[:, :, 2].mean()]
    except Exception as e:
        log("stats failed", path, repr(e)[:120])
        return [np.nan] * len(STAT_COLS)

def stats_frame(df, photos):
    rows = np.full((len(df), len(STAT_COLS)), np.nan)
    for i, pid in enumerate(df.PetID):
        p = photos.get(pid)
        if p is not None:
            rows[i] = photo_stats(p)
        if i % 4000 == 3999:
            log("stats", i + 1, "/", len(df))
    out = pd.DataFrame(rows, columns=STAT_COLS, index=df.index)
    out["img_has"] = df.PetID.isin(photos).astype(float).values
    return out

tr_stats = stats_frame(tr, tr_photos)
te_stats = stats_frame(te, te_photos)

AGG_IDX = {c: STAT_COLS.index(c) for c in
           ["img_kb", "img_bright", "img_contrast", "img_sat", "img_colorful",
            "img_sharp", "img_edge", "img_center_diff", "img_dark_frac", "img_bright_frac"]}

def multi_stats_frame(df, multi):
    cols = [f"mp_{c}_mean" for c in AGG_IDX] + \
           ["mp_sharp_max", "mp_bright_std", "mp_sharp_std", "mp_n", "mp_has_multi"]
    rows = np.full((len(df), len(cols)), np.nan)
    for i, pid in enumerate(df.PetID):
        ps = multi.get(pid)
        if not ps:
            rows[i, -2:] = [0.0, 0.0]
            continue
        arr = np.array([photo_stats(p) for p in ps], dtype=np.float64)
        for j, c in enumerate(AGG_IDX):
            rows[i, j] = np.nanmean(arr[:, AGG_IDX[c]])
        rows[i, len(AGG_IDX)] = np.nanmax(arr[:, AGG_IDX["img_sharp"]])
        rows[i, len(AGG_IDX) + 1] = np.nanstd(arr[:, AGG_IDX["img_bright"]])
        rows[i, len(AGG_IDX) + 2] = np.nanstd(arr[:, AGG_IDX["img_sharp"]])
        rows[i, -2] = len(ps)
        rows[i, -1] = float(len(ps) >= 2)
        if i % 4000 == 3999:
            log("multi stats", i + 1, "/", len(df))
    return pd.DataFrame(rows, columns=cols, index=df.index)

tr_stats = pd.concat([tr_stats, multi_stats_frame(tr, tr_multi)], axis=1)
te_stats = pd.concat([te_stats, multi_stats_frame(te, te_multi)], axis=1)
log("multi stats done; train mp_n mean", float(tr_stats.mp_n.mean()),
    "has_multi frac", float(tr_stats.mp_has_multi.mean()))
log("stats done; train non-null bright", int(tr_stats.img_bright.notna().sum()))

if os.environ.get("IMG_EXP_SMOKE"):
    print(te_stats.describe().T[["count", "mean"]].to_string())
    print("SMOKE_OK")
    raise SystemExit(0)

if len(tr_photos) < 0.5 * len(tr):
    print("RESULT_JSON", json.dumps({"error": "train first-photo coverage <50%",
          "coverage": len(tr_photos) / len(tr)}))
    raise SystemExit(1)

# ---------------- ResNet50 embedding (optional, GPU) ----------------
def embeddings(df, multi):
    """Return ((n,2048) mean-pooled emb, (n,) dispersion); NaN where no photo; or (None, None)."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import Dataset, DataLoader
        from torchvision import models
        weights = models.ResNet50_Weights.DEFAULT
        net = models.resnet50(weights=weights)
        net.fc = nn.Identity()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = net.to(device).eval()
        tfm = weights.transforms()
        log("embedding device", device, "torch", torch.__version__)
    except Exception as e:
        log("embedding unavailable:", repr(e)[:300])
        return None, None
    flat = []          # (row_index, path) for every photo used
    for i, pid in enumerate(df.PetID):
        for p in multi.get(pid, []):
            flat.append((i, p))
    paths = [p for _, p in flat]
    idx = list(range(len(flat)))

    class DS(Dataset):
        def __len__(self):
            return len(idx)
        def __getitem__(self, k):
            p = paths[idx[k]]
            try:
                with Image.open(p) as im:
                    return tfm(im.convert("RGB")), k
            except Exception:
                return torch.zeros(3, 224, 224), k

    per_photo = np.zeros((len(flat), 2048), dtype=np.float32)
    dl = DataLoader(DS(), batch_size=64, shuffle=False, num_workers=2)
    import torch as _t
    with _t.no_grad():
        for xb, kb in dl:
            emb = net(xb.to(device)).cpu().numpy()
            for row, k in zip(emb, kb.numpy()):
                per_photo[int(k)] = row
    out = np.full((len(df), 2048), np.nan, dtype=np.float32)
    disp = np.full(len(df), np.nan, dtype=np.float64)
    owners = np.array([i for i, _ in flat])  # nondecreasing: built in df order
    bounds = np.flatnonzero(np.r_[True, owners[1:] != owners[:-1], True])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        i = owners[lo]
        rows = per_photo[lo:hi].astype(np.float64)
        mu = rows.mean(axis=0)
        out[i] = mu
        if len(rows) >= 2:
            cos = rows @ mu / (np.linalg.norm(rows, axis=1) * np.linalg.norm(mu) + 1e-9)
            disp[i] = 1.0 - float(cos.mean())
        else:
            disp[i] = 0.0
    log("embeddings done", out.shape, "photos", len(flat),
        "rows filled", int(np.isfinite(out[:, 0]).sum()),
        "dispersion mean", float(np.nanmean(disp)))
    return out, disp

tr_emb, tr_disp = embeddings(tr, tr_multi)
te_emb, te_disp = embeddings(te, te_multi) if tr_emb is not None else (None, None)
if tr_emb is not None:
    tr_stats["emb_dispersion"] = tr_disp
    te_stats["emb_dispersion"] = te_disp
np.savez_compressed("/kaggle/working/image_features.npz" if Path("/kaggle/working").exists()
                    else "image_features.npz",
                    tr_stats=tr_stats.values, te_stats=te_stats.values,
                    tr_emb=tr_emb if tr_emb is not None else np.zeros((0,)),
                    te_emb=te_emb if te_emb is not None else np.zeros((0,)),
                    tr_petid=tr.PetID.values, te_petid=te.PetID.values)



# ---------------- v3 ensemble, same folds as v2 ----------------
svd_pairs = []
tfidf_oof = np.zeros(len(tr))
for i, (a, b) in enumerate(FOLDS):
    tfidf_oof[b], Za, Zb = tfidf_fold(a, b)
    svd_pairs.append((Za, Zb))
    log("tfidf fold", i)

def emb_pca_fit(E_fit, ncomp):
    mu = np.nanmean(E_fit.astype(np.float64), axis=0)
    Ei = np.where(np.isfinite(E_fit), E_fit.astype(np.float64), mu)
    pca = PCA(n_components=ncomp, random_state=42).fit(Ei)
    sd = pca.transform(Ei).std(0) + 1e-9
    return mu, pca, sd

def emb_pca_apply(E, mu, pca, sd):
    Ei = np.where(np.isfinite(E), E.astype(np.float64), mu)
    return pca.transform(Ei) / sd

def augment(Xa, Xb, a, b):
    for c in tr_stats.columns:
        Xa[c] = tr_stats[c].values[a]; Xb[c] = tr_stats[c].values[b]
    mu, pca, sd = emb_pca_fit(tr_emb[a], 32)
    Za = emb_pca_apply(tr_emb[a], mu, pca, sd)
    Zb = emb_pca_apply(tr_emb[b], mu, pca, sd)
    for j in range(32):
        Xa[f"emb{j}"] = Za[:, j]; Xb[f"emb{j}"] = Zb[:, j]
    return Xa, Xb

assert tr_emb is not None, "embedding required for v5"
oofs = {}
for kind in ["hgb", "lgb", "xgb", "cat"]:
    oof = np.zeros(len(tr))
    for i, (a, b) in enumerate(FOLDS):
        Xa, Xb = build_fold(a, b, svd_pairs[i], True, True)
        Xa, Xb = augment(Xa, Xb, a, b)
        oof[b] = np.mean([fit_predict(kind, Xa, y[a], Xb, seed=s)[0]
                          for s in (42, 7, 2026)], axis=0)
        log(kind, "fold", i, "auc", round(roc_auc_score(y[b], oof[b]), 4))
    oofs[kind] = oof
oofs["tfidf_lr"] = tfidf_oof

emb_oof = np.zeros(len(tr))
for i, (a, b) in enumerate(FOLDS):
    mu, pca, sd = emb_pca_fit(tr_emb[a], 64)
    Za = emb_pca_apply(tr_emb[a], mu, pca, sd)
    Zb = emb_pca_apply(tr_emb[b], mu, pca, sd)
    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(C=0.5, max_iter=1000)).fit(Za, y[a])
    emb_oof[b] = lr.predict_proba(Zb)[:, 1]
    log("emb_lr fold", i, "auc", round(roc_auc_score(y[b], emb_oof[b]), 4))
oofs["emb_lr"] = emb_oof

results = {k: mtr(v) for k, v in oofs.items()}
for k in results:
    log(k, {m: round(results[k][m], 4) for m in ("auc", "ap", "logloss", "acc@0.5")})

names = list(oofs); P = np.column_stack([oofs[n] for n in names])
results["ensemble_simple_mean"] = mtr(P.mean(1))
rng = np.random.default_rng(0); best_w, best_ll = None, 1e9
cands = [np.ones(len(names)) / len(names)] + [np.eye(len(names))[i] for i in range(len(names))]
cands += list(rng.dirichlet(np.ones(len(names)) * 1.5, size=8000))
for w in cands:
    ll = log_loss(y, np.clip(P @ w, 1e-6, 1 - 1e-6))
    if ll < best_ll:
        best_ll, best_w = ll, w
ens = P @ best_w
results["ensemble_weighted"] = mtr(ens)
weights = {n: float(w) for n, w in zip(names, best_w)}
log("weights", {k: round(v, 3) for k, v in weights.items()})
log("simple  ", {m: round(results["ensemble_simple_mean"][m], 4) for m in ("auc", "ap", "logloss")})
log("weighted", {m: round(results["ensemble_weighted"][m], 4) for m in ("auc", "ap", "logloss")})

eps = 1e-6
logit = np.log(np.clip(ens, eps, 1 - eps) / (1 - np.clip(ens, eps, 1 - eps))).reshape(-1, 1)
platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
results["ensemble_weighted_platt_oof"] = mtr(platt.predict_proba(logit)[:, 1])
log("platt(oof-fit)", {m: round(results["ensemble_weighted_platt_oof"][m], 4)
                       for m in ("auc", "ap", "logloss", "ece10")})

slices = {}
for label, mask in [("dog", tr.Type == 1), ("cat", tr.Type == 2),
                    ("has_photo", tr.PhotoAmt > 0), ("no_photo", tr.PhotoAmt == 0)]:
    m = mask.values
    slices[label] = {"n": int(m.sum()), "pos_rate": float(y[m].mean()),
                     "auc": float(roc_auc_score(y[m], ens[m])),
                     "mean_pred": float(ens[m].mean())}
log("slices", json.dumps(slices))

# ---- final fit on full train, score test ----
vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3,
                      max_features=12000, sublinear_tf=True)
Xall_tfidf = vec.fit_transform(tr.Description.fillna(""))
Xte_tfidf = vec.transform(te.Description.fillna(""))
lr_tfidf = LogisticRegression(C=1.0, max_iter=1000).fit(Xall_tfidf, y)
svd = TruncatedSVD(n_components=48, random_state=42)
Za = svd.fit_transform(Xall_tfidf); Zb = svd.transform(Xte_tfidf)
mu_s, sd_s = Za.mean(0), Za.std(0) + 1e-9
Xa = add_te_train_oof(X0.copy(), RAW, y)
Xb = add_te(X0_TE.copy(), RAW, y, RAW_TE)
for j in range(48):
    Xa[f"svd{j}"] = ((Za - mu_s) / sd_s)[:, j]
    Xb[f"svd{j}"] = ((Zb - mu_s) / sd_s)[:, j]
for c in tr_stats.columns:
    Xa[c] = tr_stats[c].values; Xb[c] = te_stats[c].values
mu_e, pca_e, sd_e = emb_pca_fit(tr_emb, 32)
Za_e = emb_pca_apply(tr_emb, mu_e, pca_e, sd_e)
Zb_e = emb_pca_apply(te_emb, mu_e, pca_e, sd_e)
for j in range(32):
    Xa[f"emb{j}"] = Za_e[:, j]; Xb[f"emb{j}"] = Zb_e[:, j]

test_pred = {}
for kind in ["hgb", "lgb", "xgb", "cat"]:
    test_pred[kind] = np.mean([fit_predict(kind, Xa, y, Xb, seed=s)[0]
                               for s in (42, 7, 2026)], axis=0)
    log("final", kind, "test mean", round(float(test_pred[kind].mean()), 4))
test_pred["tfidf_lr"] = lr_tfidf.predict_proba(Xte_tfidf)[:, 1]
mu64, pca64, sd64 = emb_pca_fit(tr_emb, 64)
lr_emb = make_pipeline(StandardScaler(),
                       LogisticRegression(C=0.5, max_iter=1000)).fit(
                           emb_pca_apply(tr_emb, mu64, pca64, sd64), y)
test_pred["emb_lr"] = lr_emb.predict_proba(emb_pca_apply(te_emb, mu64, pca64, sd64))[:, 1]

Pt = np.column_stack([test_pred[n] for n in names])
ens_te = Pt @ best_w
logit_te = np.log(np.clip(ens_te, eps, 1 - eps) / (1 - np.clip(ens_te, eps, 1 - eps))).reshape(-1, 1)
ens_te_cal = platt.predict_proba(logit_te)[:, 1]

out = te[["PetID", "Type", "Name", "Age", "Gender", "Fee", "PhotoAmt", "State"]].copy()
out["lag_risk"] = ens_te_cal; out["lag_risk_raw"] = ens_te
for n in names:
    out[f"pred_{n}"] = test_pred[n]
work = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
out.sort_values("lag_risk", ascending=False).to_csv(work / "test_lag_risk_v5.csv", index=False)
np.savez_compressed(work / "oof_v5.npz", **{k: v for k, v in oofs.items()}, ens=ens)

DEMO16 = ["0070b950a", "0113cedff", "0487529d4", "09f0df7d1", "0f82cea1e",
          "37a0b72a4", "3c90f3f54", "548bcf206", "669695dd6", "a3787f15e",
          "bae7c4b1c", "be85036be", "c2bbbdde2", "e02abc8a3", "e2dfc2935",
          "f153b465f"]
score = dict(zip(out.PetID, out.lag_risk))
demo16 = {pid: float(score[pid]) for pid in DEMO16 if pid in score}
log("demo16", json.dumps({k: round(v, 3) for k, v in demo16.items()}))

summary = {
    "coverage_train": len(tr_photos) / len(tr),
    "coverage_test": len(te_photos) / len(te),
    "validation": "v5: ResNet50 multi-photo (<=3) mean-pool emb + multi-photo aggregates + dispersion, 3-seed GBMs; 5-fold stratified CV seed42, same folds as v2/v3; fold-fitted TF-IDF/SVD/TE/PCA; inner-split early stopping",
    "results": results, "weights": weights, "slices": slices,
    "test_summary": {"mean": float(ens_te_cal.mean()), "max": float(ens_te_cal.max()),
                     "frac_ge_0.7": float((ens_te_cal >= 0.7).mean())},
    "demo16": demo16, "runtime_s": round(time.time() - T0, 1),
}
print("RESULT_JSON", json.dumps(summary))
log("done")
