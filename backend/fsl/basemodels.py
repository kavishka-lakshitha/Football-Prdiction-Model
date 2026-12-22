"""Models 03, 05-08, 11: Elo-logit, XGBoost, LightGBM, CatBoost, logistic regression, neural network.
All are 'fundamental' models: none sees bookmaker prices, so disagreement with the market is informative."""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TREE = dict(lr=.04, n=260, leaves=20, min_child=250, sub=.8, col=.5, l2=10.)
ELO_COLS = ["elo_d", "lg_hw", "lg_d"]
LIN = ["elo_d", "lg_h", "lg_a", "lg_hw", "lg_d", "rest_h", "rest_a", "cong_h", "cong_a", "gf10_h", "ga10_h", "gf10_a",
       "ga10_a", "pts10_h", "pts10_a", "gfV_h", "gaV_h", "gfV_a", "gaV_a", "sppg_h", "sppg_a", "cs_h", "cs_a", "fts_h",
       "fts_a", "ldc_h", "ldc_a", "lba_h", "lba_a", "stf10_h", "sta10_h", "stf10_a", "sta10_a", "has_shots"]


def design(F: pd.DataFrame) -> pd.DataFrame:
    X = F.copy()
    for k, a in (("dc", "ldc"), ("bayes", "lba")):
        X[a + "_h"], X[a + "_a"] = np.log(F[k + "_lh"]), np.log(F[k + "_la"])
    X["has_shots"] = F.stf10_h.notna().astype(float)
    X["sum_l"] = F.dc_lh + F.dc_la
    return X.drop(columns=["n_div"], errors="ignore")


def _elo_x(X):
    e = X.elo_d.values / 200
    return np.stack([e, np.abs(e), e ** 2, X.lg_hw.values, X.lg_d.values], 1)


class Base:
    """One target ('res' -> 3 classes H/D/A, 'over' -> P(over 2.5)) for one algorithm."""

    def __init__(self, algo, target, tree=None, seed=7):
        self.algo, self.target, self.p, self.seed = algo, target, {**TREE, **(tree or {})}, seed

    def fit(self, X, y, cats=None):
        a, p, multi = self.algo, self.p, self.target == "res"
        if a == "elo":
            self.m = LogisticRegression(C=10, max_iter=500).fit(_elo_x(X), y)
        elif a in ("logit", "nn"):
            est = (LogisticRegression(C=.02, max_iter=500) if a == "logit" else
                   MLPClassifier((32, 16), alpha=2., batch_size=1024, learning_rate_init=2e-3, max_iter=14,
                                 random_state=self.seed))
            self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est).fit(X[LIN], y)
        elif a == "lgbm":
            self.cols = list(X)
            self.m = lgb.LGBMClassifier(n_estimators=p["n"], learning_rate=p["lr"], num_leaves=p["leaves"],
                                        min_child_samples=p["min_child"], subsample=p["sub"], subsample_freq=1,
                                        colsample_bytree=p["col"], reg_lambda=p["l2"], verbose=-1, n_jobs=2,
                                        random_state=self.seed).fit(X, y)
        elif a == "xgb":
            self.m = xgb.XGBClassifier(n_estimators=p["n"], learning_rate=p["lr"], max_leaves=p["leaves"], max_depth=0,
                                       grow_policy="lossguide", tree_method="hist", min_child_weight=p["min_child"] / 5,
                                       subsample=p["sub"], colsample_bytree=p["col"], reg_lambda=p["l2"], n_jobs=2,
                                       objective="multi:softprob" if multi else "binary:logistic",
                                       random_state=self.seed).fit(X, y)
        elif a == "cat":
            Z = pd.concat([X, cats.astype(str)], axis=1)
            self.m = CatBoostClassifier(iterations=300, learning_rate=.08, depth=5, l2_leaf_reg=20, rsm=.4,
                                        border_count=64, max_ctr_complexity=1, thread_count=2, verbose=False,
                                        allow_writing_files=False, random_seed=self.seed,
                                        cat_features=list(cats)).fit(Z, y)
        return self

    def predict(self, X, cats=None):
        a = self.algo
        if a == "elo":
            P = self.m.predict_proba(_elo_x(X))
        elif a in ("logit", "nn"):
            P = self.m.predict_proba(X[LIN])
        elif a == "cat":
            P = self.m.predict_proba(pd.concat([X, cats.astype(str)], axis=1))
        else:
            P = self.m.predict_proba(X)
        return P if self.target == "res" else P[:, 1]
