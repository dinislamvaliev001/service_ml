"""Model evaluation."""

import numpy as np
from src.common.config import settings
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, balanced_accuracy_score, f1_score, log_loss, brier_score_loss, average_precision_score

def calc_lift(y_true: np.ndarray, y_pred_pbs: np.ndarray) -> float:
    """Вычисляет Lift для верхнего дециля предсказаний."""
    overall_rate = y_true.mean()
    sorted_idx = np.argsort(y_pred_pbs)
    i90 = int(round(len(y_true) * 0.9))
    top_decile = y_true[sorted_idx[i90:]].mean()
    return top_decile / overall_rate
   
def calc_log_loss_and_brier(y_true: np.ndarray, y_pred_pbs: np.ndarray) -> float:
    """Смешанная метрика: log loss и brier score с учетом редкого класса."""
    y_pred_pbs = np.clip(y_pred_pbs, 1e-15, 1 - 1e-15)
    ll = log_loss(y_true, y_pred_pbs)
    mask = y_true == 1
    br = np.mean((y_true[mask] - y_pred_pbs[mask])**2)
    scale_pos_weight = (y_true == 0).sum() / (y_true == 1).sum()
    alpha = 0.5 * np.log(scale_pos_weight)
    return (ll + alpha * br) / (1 + alpha)
   
def calc_brier_loss_weighted(y_true: np.ndarray, y_pred_pbs: np.ndarray) -> float:
    """Взвешенный Brier loss по классам."""
    mask0, mask1 = y_true == 0, y_true == 1
    return np.mean([
        brier_score_loss(y_true[mask0], y_pred_pbs[mask0]),
        brier_score_loss(y_true[mask1], y_pred_pbs[mask1])
    ])
   
def calc_log_loss_weighted(y_true: np.ndarray, y_pred_pbs: np.ndarray) -> float:
    """Взвешенный log loss для несбалансированных классов."""
    sample_weight = np.where(
        y_true == 1,
        (y_true == 0).sum() / (y_true == 1).sum(),
        1.0
    )
    return log_loss(y_true, y_pred_pbs, sample_weight=sample_weight)
   
def calc_focal_loss(y_true: np.ndarray, y_pred_pbs: np.ndarray, gamma: float = 0.01) -> float:
    """Focal loss для бинарной классификации."""
    y_pred_pbs = np.clip(y_pred_pbs, 1e-15, 1 - 1e-15)
    alpha = (y_true == 0).sum() / len(y_true)
    fl = -y_true * np.log(y_pred_pbs) * alpha * (1 - y_pred_pbs)**gamma \
            - (1 - y_true) * np.log(1 - y_pred_pbs) * (1 - alpha) * y_pred_pbs**gamma
    return fl.mean()

def evaluate(model, X_val, y_val) -> float:
    """
    Evaluate model using metric defined in settings.SEARCH_METRIC.
    ...
    """
    metric = settings.search_metric
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]

    if metric in ["roc_auc", "AuROC"]:
        return roc_auc_score(y_val, y_pred_proba)

    elif metric in ["average_precision", "AuPR"]:
        return average_precision_score(y_val, y_pred_proba)

    elif metric in ["balanced_accuracy", "Balanced Accuracy"]:
        return balanced_accuracy_score(y_val, y_pred)

    elif metric in ["f1", "F1"]:
        return f1_score(y_val, y_pred)

    elif metric == "Lift":
        return calc_lift(y_val, y_pred_proba)

    elif metric == "Lloss&Brier":
        return calc_log_loss_and_brier(y_val, y_pred_proba)

    elif metric == "Brier loss weight":
        return calc_brier_loss_weighted(y_val, y_pred_proba)

    elif metric == "Log loss weight":
        return calc_log_loss_weighted(y_val, y_pred_proba)

    elif metric == "Focal loss":
        return calc_focal_loss(y_val, y_pred_proba)

    elif metric == "Log loss":
        return log_loss(y_val, y_pred_proba)
    
    elif metric == "Brier loss":
        return brier_score_loss(y_val, y_pred_proba)
    else:
        raise ValueError(f"Unsupported metric {metric} in settings.search_metric")