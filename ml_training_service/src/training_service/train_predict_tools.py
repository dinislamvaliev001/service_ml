# Import dependencies
from loguru import logger
import numpy as np
import pandas as pd
import warnings
import os
import glob
import joblib
import json

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    make_scorer,
    roc_auc_score,
    brier_score_loss,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold, RandomizedSearchCV
from collections import Counter
from xgboost import XGBClassifier

from src.common.pipeline import create_full_pipeline
from src.common.config import settings
from src.training_service.registry_client import register_model
from src.training_service.evaluator import evaluate as evaluate_model

# ----------------- Константы ---------------------------
TARGET = 'target'
# ----------------- Метрики ----------------------------

def collect_all_metrics(
    model, 
    X: pd.DataFrame, 
    y_true: np.ndarray
    ) -> dict[str, float]:
    """
    Собирает все метрики для логирования, используя evaluate_model.
    ВНИМАНИЕ: evaluator.evaluate использует settings.search_metric,
    поэтому здесь мы временно меняем её для каждой метрики.
    """
    original_search_metric = settings.search_metric
    all_results = {}

    metrics_to_collect = [
    'AuROC', 'AuPR', 'Balanced Accuracy', 'F1',
    'Lift', 'Lloss&Brier', 'Brier loss weight', 'Log loss weight', 'Focal loss',
    'Log loss', 'Brier loss'
    ]

    for metric_name in metrics_to_collect:
        try:
            settings.search_metric = metric_name
            score = evaluate_model(model, X, y_true)
            all_results[metric_name] = score
        except ValueError as e:
            logger.warning(f"Метрика '{metric_name}' не может быть вычислена evaluator.py: {e}")
        except Exception as e:
            logger.error(f"Ошибка при вычислении метрики '{metric_name}': {e}")

    settings.search_metric = original_search_metric
    return all_results

# ----------------- Чтение данных -----------------------------
def load_data(file_path: str) -> pd.DataFrame:
    """Загружает CSV файл и возвращает DataFrame."""
    return pd.read_csv(file_path)

# ----------------- Деление данных на train, val и test -----------------------------
def split_data(data: pd.DataFrame, rnd_state: int, target_col_name: str = 'exited'):
    """Формирует обучающий, валидационный и тестовый датасеты."""
    
    if target_col_name not in data.columns:
        raise ValueError(f"Target column '{target_col_name}' not found in data.")

    X = data.drop(columns=[target_col_name])
    y = data[target_col_name].to_numpy().ravel()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, shuffle=True, random_state=rnd_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, shuffle=True, random_state=rnd_state
    )

    for name, y_ in zip(['Train', 'Validation', 'Test'], [y_train, y_val, y_test]):
        logger.info(f"{name} set size: {len(y_)}")
        counts = Counter(y_)
        for k, v in counts.items():
            logger.info(f"Class {k}: {v} ({v / len(y_) * 100:.2f}%)")

    return X_train, y_train, X_val, y_val, X_test, y_test

# ----------------- Обучение модели с подбором гиперпараметров -----------------
def train_model(
    model_pipeline,
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    groups=None,
    # scoring: dict = SCORE_DICT,
    n_iter: int = 50,
    random_state: int = 42
) -> tuple[RandomizedSearchCV, dict, dict]:
    """Обучение модели с подбором гиперпараметров."""
    if groups is not None:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    scoring_for_randomized_search = ['roc_auc', 'average_precision', 'balanced_accuracy', 'f1']
    model_cv = RandomizedSearchCV(
        estimator=model_pipeline,
        param_distributions=param_grid,
        scoring=scoring_for_randomized_search,
        cv=cv,
        refit='roc_auc',
        n_iter=n_iter,
        n_jobs=-1,
        random_state=random_state
    )

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=UserWarning)
        model_cv.fit(X_train, y_train, groups=groups if groups is not None else None)

    y_pred_train = model_cv.predict(X_train)
    y_pred_proba_train = model_cv.predict_proba(X_train)[:, 1]
    # train_metrics = calc_metrics(y_train, y_pred_train, y_pred_proba_train)
    train_metrics = collect_all_metrics(model_cv.best_estimator_, X_train, y_train)

    y_pred_val = model_cv.predict(X_val)
    y_pred_proba_val = model_cv.predict_proba(X_val)[:, 1]
    # val_metrics = calc_metrics(y_val, y_pred_val, y_pred_proba_val)
    val_metrics = collect_all_metrics(model_cv.best_estimator_, X_val, y_val)

    return model_cv, train_metrics, val_metrics


# ----------------- Общая функция -----------------
def train_predict_churn(
    score_mode: str,
    model_folder: str,
    model_prefix_name: str,
    model_version: str,
    rnd_state: int,
    gain_matrix: np.array,
    most_avail_dt_rep: str,
    # file_path: str = 'train.csv'
    file_path: str = settings.train_data_path
) -> None:
    """Обертка для всего процесса обучения и предсказания."""

    logger.info("Загрузка данных...")
    data = load_data(file_path)
    data.columns = data.columns.str.lower() # Convert column names to lowercase
    logger.info(f"Загружено {len(data)} строк.")

    logger.info("Разделение на train, val, test...")
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(data, rnd_state=rnd_state, target_col_name='exited')

    logger.info("Инициализация модели и пайплайна...")
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    clf = XGBClassifier(
        n_estimators=750, objective='binary:logistic', eval_metric='logloss',
        random_state=rnd_state, scale_pos_weight=scale_pos_weight, n_jobs=-1,
        early_stopping_rounds=50
    )
    model_pipeline = create_full_pipeline(clf=clf)

    param_grid = {
        'classifier__max_depth': [3, 4, 5],
        'classifier__min_child_weight': [1, 3, 5, 7, 9],
        'classifier__gamma': [0, 0.1, 0.3, 0.5, 1],
        'classifier__subsample': [0.6, 0.8, 1.0],
        'classifier__colsample_bytree': [0.6, 0.8, 1.0],
        'classifier__learning_rate': [0.001, 0.005, 0.01, 0.05],
        'classifier__n_estimators': [200, 400, 800, 1200],
        'classifier__scale_pos_weight': [1, 3, 5, scale_pos_weight],
    }

    logger.info("Обучение модели с подбором гиперпараметров...")
    model_pipeline.named_steps['classifier'].early_stopping_rounds = None
    model_cv, train_metrics, val_metrics = train_model(
        model_pipeline=model_pipeline, param_grid=param_grid,
        X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
        n_iter=50, random_state=rnd_state
    )

    best_params = model_cv.best_params_
    logger.info(f"Лучшие параметры: {best_params}")
    logger.info(f"Метрики на обучении: {train_metrics}")
    logger.info(f"Метрики на валидации: {val_metrics}")

    # Валидация и сохранение модели через registry_client

    validation_metric_value_for_decision = evaluate_model(model_cv.best_estimator_, X_val, y_val)
    if validation_metric_value_for_decision is None:
        logger.error(f"Метрика '{settings.search_metric}' не может быть вычислена на валидационном наборе.")
        logger.info("Модель не зарегистрирована.")
    else:
        is_higher_better = settings.search_metric in ['average_precision', 'roc_auc', 'balanced_accuracy', 'f1']
        if (is_higher_better and validation_metric_value_for_decision >= settings.metric_threshold) or \
            (not is_higher_better and validation_metric_value_for_decision <= settings.metric_threshold):

            logger.info(f"Метрика '{settings.search_metric}' ({validation_metric_value_for_decision:.4f}) соответствует порогу ({settings.metric_threshold:.4f}).")
            logger.info("Registering model...")

                # Собираем все метрики для регистрации
            all_metrics = {
                "training_metrics": collect_all_metrics(model_cv.best_estimator_, X_train, y_train),
                "validation_metrics": collect_all_metrics(model_cv.best_estimator_, X_val, y_val),
                "hyperparameters": best_params,
            }

            register_model(
                model_object=model_cv.best_estimator_,
                metrics=all_metrics,
                model_prefix_name=model_prefix_name,
                model_version=model_version
            )
        else:
            logger.warning(f"Метрика '{settings.search_metric}' ({validation_metric_value_for_decision:.4f}) НЕ прошла порог ({settings.metric_threshold:.4f}). Модель не зарегистрирована.")

        # Скоринг на тестовых данных
        logger.info("Скоринг тестовой выборки...")
        final_model = model_cv.best_estimator_
        y_pred_test = final_model.predict(X_test)
        y_pred_proba_test = final_model.predict_proba(X_test)[:, 1]

        if score_mode == 'test':
            test_metrics = collect_all_metrics(final_model, X_test, y_test)
            logger.info(f"Метрики на тесте: {test_metrics}")

        logger.info("Скоринг завершен.")