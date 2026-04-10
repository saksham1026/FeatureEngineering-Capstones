"""
src/helpers.py
Reusable helper functions for the Feature Engineering Capstone.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.ensemble import RandomForestClassifier

SEED = 42


def quick_rf_eval(X_tr, X_te, y_tr, y_te, label="Model"):
    """Train a 200-tree Random Forest and return a metrics dict."""
    X_tr_ = X_tr.fillna(X_tr.median(numeric_only=True))
    X_te_ = X_te.fillna(X_tr.median(numeric_only=True))
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(X_tr_, y_tr)
    y_hat  = rf.predict(X_te_)
    y_prob = rf.predict_proba(X_te_)[:, 1]
    return {
        "Version"       : label,
        "Feature Count" : X_tr_.shape[1],
        "Accuracy"      : round(accuracy_score(y_te, y_hat), 4),
        "ROC-AUC"       : round(roc_auc_score(y_te, y_prob), 4),
        "F1-Score"      : round(f1_score(y_te, y_hat), 4),
    }


def month_to_season(m):
    """Map an integer month to a season string."""
    if m in [12, 1, 2]: return "Winter"
    if m in [3, 4, 5]:  return "Spring"
    if m in [6, 7, 8]:  return "Summer"
    return "Autumn"


def remove_high_corr(df, threshold=0.85):
    """Return a list of columns to drop due to high pairwise correlation."""
    corr = df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [col for col in upper.columns if any(upper[col] > threshold)]


def leakage_safe_group_mean(df_train, df_full, group_col, target_col, new_col):
    """
    Compute group mean on train only, then join to full dataframe.
    Prevents target leakage from aggregated features.
    """
    mapping = df_train.groupby(group_col)[target_col].mean().rename(new_col)
    return df_full.join(mapping, on=group_col, how="left")
