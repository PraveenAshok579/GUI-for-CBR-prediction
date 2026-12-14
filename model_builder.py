"""Builds the final CBR model, its conformal calibration and the applicability domain.

The procedure is identical to CBR_GUI_export_model.py and to the revised manuscript:
CBR-stratified 80:20 split (seed 42), final GBR (one-SE setting), normalized and split
conformal calibration (proper training 218 / calibration 73, repeat 0) and a 5-NN
applicability domain. Training here, instead of loading a saved model file, removes any
dependence on the scikit-learn version installed on the server.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET, SEED, TEST_SIZE, CAL_FRAC = "CBR", 42, 0.20, 0.25
ALPHAS = [0.10, 0.05]
# Final GBR settings of the revised manuscript (used if no JSON file is supplied)
DEFAULT_GBR = {"n_estimators": 100, "learning_rate": 0.03, "max_depth": 6,
               "subsample": 0.9434064488621867, "min_samples_leaf": 1}


def find_files(folder):
    """Locate the data file and (optionally) the hyperparameter JSON in the app folder."""
    data = None
    for pat in ["CBR Data.xlsx", "CBR_Data.xlsx", "*.xlsx", "*.csv"]:
        hits = sorted(glob.glob(os.path.join(folder, pat)))
        hits = [h for h in hits if not os.path.basename(h).startswith(("~$", "cbr_predictions"))]
        if hits:
            data = hits[0]
            break
    js = sorted(glob.glob(os.path.join(folder, "final_hyperparameters*.json")))
    return data, (js[-1] if js else None)


def _conformal_q(scores, alpha):
    n = len(scores)
    return np.sort(scores)[min(int(np.ceil((n + 1) * (1 - alpha))), n) - 1]


def build_bundle(data_path, params_path=None):
    df = pd.read_csv(data_path) if data_path.lower().endswith(".csv") else pd.read_excel(data_path)
    df.columns = [str(c).strip() for c in df.columns]
    features = [c for c in df.columns if c != TARGET]
    X_all = df[features].to_numpy(dtype=float)
    y_all = df[TARGET].to_numpy(dtype=float)

    gp = dict(DEFAULT_GBR)
    if params_path:
        with open(params_path) as f:
            gp = json.load(f)["GBR"]

    def gbr_pipe():
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("model", GradientBoostingRegressor(**{"random_state": SEED, **gp}))])

    # identical split
    strata = pd.qcut(y_all, q=5, labels=False, duplicates="drop")
    idx_tr, idx_te = train_test_split(np.arange(len(y_all)), test_size=TEST_SIZE,
                                      random_state=SEED, stratify=strata)
    Xtr, ytr, Xte, yte = X_all[idx_tr], y_all[idx_tr], X_all[idx_te], y_all[idx_te]

    # final point model
    model = gbr_pipe().fit(Xtr, ytr)
    p_te = model.predict(Xte)
    r2 = r2_score(yte, p_te)
    rmse = float(np.sqrt(mean_squared_error(yte, p_te)))

    # conformal calibration (repeat 0)
    st_ = pd.qcut(ytr, q=4, labels=False, duplicates="drop")
    ip, ic = train_test_split(np.arange(len(ytr)), test_size=CAL_FRAC,
                              random_state=SEED + 100 + 0, stratify=st_)
    Xp, yp, Xc, yc = Xtr[ip], ytr[ip], Xtr[ic], ytr[ic]
    point = gbr_pipe().fit(Xp, yp)
    mu_c = point.predict(Xc)
    oof = cross_val_predict(gbr_pipe(), Xp, yp, cv=KFold(5, shuffle=True, random_state=SEED))
    absr = np.abs(yp - oof)
    diff = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("model", GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=2,
                                                         subsample=0.8, random_state=SEED))]).fit(Xp, absr)
    floor = max(0.1 * np.median(absr), 1e-3)
    sig_c = np.maximum(diff.predict(Xc), floor)
    q = {a: {"split": float(_conformal_q(np.abs(yc - mu_c), a)),
             "norm": float(_conformal_q(np.abs(yc - mu_c) / sig_c, a))} for a in ALPHAS}

    # applicability domain
    scaler = StandardScaler().fit(Xtr)
    nn = NearestNeighbors(n_neighbors=6).fit(scaler.transform(Xtr))
    d_thr = float(np.percentile(nn.kneighbors(scaler.transform(Xtr))[0][:, 1:].mean(1), 95))

    # check of the deployed intervals on the untouched test set
    rows = []
    sig_t = np.maximum(diff.predict(Xte), floor)
    inside = nn.kneighbors(scaler.transform(Xte), n_neighbors=5)[0].mean(1) <= d_thr
    for a in ALPHAS:
        hw = np.where(inside, q[a]["norm"] * sig_t, q[a]["split"])
        lo, hi = np.maximum(p_te - hw, 0.0), p_te + hw
        rows.append({"Nominal": f"{int(round(100 * (1 - a)))}%",
                     "Coverage (test)": round(float(((yte >= lo) & (yte <= hi)).mean()), 3),
                     "Median width": round(float(np.median(hi - lo)), 1),
                     "Mean width": round(float(np.mean(hi - lo)), 1),
                     "Test points inside AD": f"{int(inside.sum())}/{len(inside)}"})

    return {
        "model": model, "diff": diff, "floor": float(floor), "q": q,
        "scaler": scaler, "nn": nn, "d_thr": d_thr, "features": features,
        "train_min": dict(zip(features, Xtr.min(0).round(3))),
        "train_max": dict(zip(features, Xtr.max(0).round(3))),
        "train_median": dict(zip(features, np.median(Xtr, 0).round(3))),
        "cbr_range": (float(ytr.min()), float(ytr.max())),
        "info": {"model": "Gradient boosting regressor (scikit-learn)", "settings": gp,
                 "n_train": int(len(ytr)), "n_test": int(len(yte)),
                 "test_R2": round(r2, 3), "test_RMSE": round(rmse, 2),
                 "sklearn": sklearn.__version__, "interval_check": rows,
                 "data_file": os.path.basename(data_path)},
    }
