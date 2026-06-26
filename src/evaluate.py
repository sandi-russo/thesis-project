import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score


def calculate_metrics(y_true, y_score, threshold=0.5):
    y_pred = (y_score >= threshold).astype(int)
    return {
        "auc": float(roc_auc_score(y_true, y_score)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def print_metrics(model_name, metrics, train_time):
    print(f"\n{model_name}")
    print(f"\tAUC-ROC: {metrics['auc']:.4f}")
    print(f"\tPrecision: {metrics['precision']:.4f}")
    print(f"\tRecall: {metrics['recall']:.4f}")
    print(f"\tF1: {metrics['f1']:.4f}")
    print(f"\tTime: {train_time:.1f}s")