import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OrdinalEncoder,
    RobustScaler,
)
from xgboost import XGBClassifier


# ----------------------------------------------------------------------
# 1. Feature Engineering Functions
# ----------------------------------------------------------------------


def transform_data(data: pd.DataFrame, age_col: str = "age") -> pd.DataFrame:
    """Преобразование данных и генерация новых атрибутов."""
    data = data.copy()
    
    # Приведение колонок к нижнему регистру, если они существуют
    data.columns = [col.lower() for col in data.columns]
    
    # Переименовываем, если колонка 'exited' существует
    if 'exited' in data.columns:
        data = data.rename(columns={'exited': 'target'})

    # Приведение возраста к int, если колонка существует
    if age_col in data.columns:
        data[age_col] = data[age_col].astype(int)

    # Генерация новых признаков, если необходимые колонки существуют
    if all(col in data.columns for col in ['balance', 'estimatedsalary']):
        data['balance_to_salary_ratio'] = data['balance'] / (data['estimatedsalary'] + 1)
        data['balance_salary_normalized'] = (data['balance'] - data['estimatedsalary']) / (data['estimatedsalary'] + 1)
        data['is_high_balance'] = (data['balance'] > data['balance'].median()).astype(int)
    
    if 'estimatedsalary' in data.columns:
        data['is_high_salary'] = (data['estimatedsalary'] > data['estimatedsalary'].median()).astype(int)
        data['log_salary'] = np.log1p(data['estimatedsalary'])

    if all(col in data.columns for col in ['numofproducts', 'tenure']):
        data['products_per_tenure'] = data['numofproducts'] / (data['tenure'] + 1)
        data['is_new_customer'] = (data['tenure'] < 2).astype(int)
        data['is_long_term_customer'] = (data['tenure'] > 7).astype(int)
        data['tenure_bin'] = pd.cut(data['tenure'], bins=[-1, 2, 7, 11], labels=['new', 'medium', 'long'])

    if all(col in data.columns for col in ['isactivemember', 'hascrcard', 'numofproducts']):
        data['engagement_score'] = (data['isactivemember'] * 2 + data['hascrcard'] + data['numofproducts'])

    if all(col in data.columns for col in ['geography', 'age']):
        data['germany_middle_age'] = ((data['geography'] == 'Germany') & (data['age'] >= 40) & (data['age'] <= 60)).astype(int)

    if all(col in data.columns for col in ['balance', 'isactivemember']):
        data['balance_active_interaction'] = data['balance'] * data['isactivemember']
    
    if all(col in data.columns for col in ['creditscore', 'age']):
        data['credit_age_interaction'] = data['creditscore'] * data['age']
        data['credit_score_bin'] = pd.cut(data['creditscore'], bins=[0, 600, 700, 850], labels=['low', 'medium', 'high'])
    
    if all(col in data.columns for col in ['numofproducts', 'isactivemember']):
        data['products_active_interaction'] = data['numofproducts'] * data['isactivemember']

    if 'balance' in data.columns:
        data['balance_bin'] = pd.cut(data['balance'], bins=[-np.inf, 0, 50000, 100000, np.inf], labels=['zero', 'low', 'medium', 'high'])
        data['log_balance'] = np.log1p(data['balance'])

    return data


def create_age_bin(df: pd.DataFrame, age_col: str = "age") -> pd.DataFrame:
    """Создает бины для возраста."""
    if age_col in df.columns:
        bins = [0, 13, 17, 25, 35, 45, 60, np.inf]
        labels = ["0-13", "14-17", "18-25", "26-35", "36-45", "46-60", "60+"]
        df["age_bin"] = pd.cut(
            df[age_col], bins=bins, labels=labels, right=True, include_lowest=True
        )
    return df


# ----------------------------------------------------------------------
# 2. Preprocessing ColumnTransformer
# ----------------------------------------------------------------------

def create_column_transformer(
    cat_fts: list[str], num_fts: list[str]
) -> ColumnTransformer:
    """Создает препроцессор для кодирования и масштабирования колонок."""

    # Определяем категории для OrdinalEncoder, чтобы обеспечить консистентность
    gender_cats = ["Female", "Male"]
    age_bin_cats = ["0-13", "14-17", "18-25", "26-35", "36-45", "46-60", "60+"]
    geo_cats = ["France", "Germany", "Spain"]  # Пример, может потребовать адаптации

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "gender",
                OrdinalEncoder(
                    categories=[gender_cats],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.int8,
                ),
                ["gender"],
            ),
            (
                "age_bin",
                OrdinalEncoder(
                    categories=[age_bin_cats],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.int16,
                ),
                ["age_bin"],
            ),
            (
                "geography",
                OrdinalEncoder(
                    categories=[geo_cats],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.int16,
                ),
                ["geography"],
            ),
            ("num_fts", RobustScaler(), num_fts),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


# ----------------------------------------------------------------------
# 3. Full Pipeline Assembly
# ----------------------------------------------------------------------


def create_full_pipeline(clf: XGBClassifier) -> Pipeline:
    """
    Собирает полный пайплайн: создание признаков, обработка колонок и классификатор.
    """
    # Определяем списки признаков после их создания
    cat_features = ["gender", "age_bin", "geography"]
    
    # Числовые признаки (примерный список, нужно адаптировать к вашим данным)
    num_features = [
        "creditscore",
        "age",
        "tenure",
        "balance",
        "numofproducts",
        "hascrcard",
        "isactivemember",
        "estimatedsalary",
        "balance_to_salary_ratio",
        "balance_salary_normalized",
        "is_high_balance",
        "is_high_salary",
        "products_per_tenure",
        "engagement_score",
        "is_new_customer",
        "is_long_term_customer",
        "germany_middle_age",
        "balance_active_interaction",
        "credit_age_interaction",
        "products_active_interaction",
        "log_balance",
        "log_salary",
    ]

    # Шаг 1: Трансформер для создания признаков
    feature_creator = FunctionTransformer(transform_data, validate=False)

    # Шаг 2: Трансформер для биннинга возраста
    age_binner = FunctionTransformer(create_age_bin, validate=False)

    # Шаг 3: Трансформер для кодирования и масштабирования
    column_transformer = create_column_transformer(cat_features, num_features)

    # Собираем все в один пайплайн
    pipeline = Pipeline(
        [
            ("feature_creator", feature_creator),
            ("age_binner", age_binner),
            ("column_transformer", column_transformer),
            ("classifier", clf),
        ]
    )

    return pipeline
