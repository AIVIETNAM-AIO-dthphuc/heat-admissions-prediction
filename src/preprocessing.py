import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE, TARGET_COLUMN


LEAKAGE_COLUMNS = [
    "record_id",
    "country_name",
    "respiratory_disease_rate",
    "cardio_mortality_rate",
    "vector_disease_risk_score",
    "waterborne_disease_incidents",
    "mental_health_index",
]

LAG_CLIMATE_COLUMNS = [
    "temperature_celsius",
    "temp_anomaly_celsius",
    "pm25_ugm3",
    "air_quality_index",
    "heat_wave_days",
    "precipitation_mm",
]


def load_and_parse_date(filepath) -> pd.DataFrame:
    if not filepath.exists():
        raise FileNotFoundError(
            f"Khong tim thay dataset tai {filepath}. "
            "Hay dat file CSV vao thu muc data/raw/."
        )

    dataframe = pd.read_csv(filepath)
    dataframe["date"] = pd.to_datetime(dataframe["date"], errors="coerce")
    dataframe = dataframe.sort_values(["country_code", "date"]).reset_index(drop=True)

    print(f"[1.1] Loaded data: {dataframe.shape[0]:,} rows x {dataframe.shape[1]} columns")
    print(
        "[1.1] Date range: "
        f"{dataframe['date'].min().date()} -> {dataframe['date'].max().date()}"
    )
    return dataframe


def drop_irrelevant_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    dataframe = dataframe.drop(columns=LEAKAGE_COLUMNS, errors="ignore")
    print(f"[1.2] After dropping irrelevant/leakage columns: {dataframe.shape[1]} columns")
    return dataframe


def split_features_target(
    dataframe: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    if target_column not in dataframe.columns:
        similar_columns = [
            column for column in dataframe.columns
            if target_column.lower() in column.lower()
            or column.lower() in target_column.lower()
        ]
        hint = f" Similar columns: {similar_columns}" if similar_columns else ""
        raise ValueError(f"Khong tim thay cot target '{target_column}'.{hint}")

    target = dataframe[target_column].copy()
    features = dataframe.drop(columns=[target_column]).copy()
    return features, target


def time_based_split(features: pd.DataFrame, target: pd.Series):
    train_mask = features["year"] <= 2023
    val_mask = features["year"] == 2024
    test_mask = features["year"] == 2025

    x_train = features[train_mask].copy()
    y_train = target[train_mask].copy()
    x_val = features[val_mask].copy()
    y_val = target[val_mask].copy()
    x_test = features[test_mask].copy()
    y_test = target[test_mask].copy()

    print("[1.3] Time-based split:")
    print(f"      Train: {x_train.shape[0]:,} samples")
    print(f"      Val  : {x_val.shape[0]:,} samples")
    print(f"      Test : {x_test.shape[0]:,} samples")
    return x_train, x_val, x_test, y_train, y_val, y_test


def identify_column_types(x_train: pd.DataFrame):
    meta_columns = ["year", "date", "country_code"]
    numeric_columns = x_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = x_train.select_dtypes(include=["object", "category"]).columns.tolist()
    cyclic_columns = [column for column in ["month", "week"] if column in numeric_columns]
    numeric_columns = [
        column for column in numeric_columns
        if column not in cyclic_columns + meta_columns
    ]
    return numeric_columns, categorical_columns, cyclic_columns


def impute_missing(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
):
    numeric_medians = x_train[numeric_columns].median()
    categorical_modes = x_train[categorical_columns].mode().iloc[0]

    for dataframe in [x_train, x_val, x_test]:
        dataframe[numeric_columns] = dataframe[numeric_columns].fillna(numeric_medians)
        dataframe[categorical_columns] = dataframe[categorical_columns].fillna(categorical_modes)

    print("[1.4] Imputed missing values with train median/mode")
    return x_train, x_val, x_test


def iqr_capping(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    numeric_columns: list[str],
):
    bounds = {}
    for column in numeric_columns:
        q1 = x_train[column].quantile(0.25)
        q3 = x_train[column].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        bounds[column] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    for column, (lower_bound, upper_bound) in bounds.items():
        for dataframe in [x_train, x_val, x_test]:
            dataframe[column] = dataframe[column].clip(
                lower=lower_bound,
                upper=upper_bound,
            )

    print(f"[1.5] IQR capping applied to {len(bounds)} numeric columns")
    return x_train, x_val, x_test


def add_lag_and_rolling_features_global(dataframe: pd.DataFrame) -> pd.DataFrame:
    dataframe = dataframe.copy()
    available_lag_columns = [
        column for column in LAG_CLIMATE_COLUMNS
        if column in dataframe.columns
    ]

    grouped = dataframe.groupby("country_code", sort=False)
    for column in available_lag_columns:
        dataframe[f"{column}_lag1"] = grouped[column].shift(1)

    if "temperature_celsius" in dataframe.columns:
        temperature_by_country = grouped["temperature_celsius"]
        dataframe["temp_rolling_mean_2w"] = temperature_by_country.transform(
            lambda series: series.rolling(window=2, min_periods=1).mean().shift(1)
        )
        dataframe["temp_rolling_mean_4w"] = temperature_by_country.transform(
            lambda series: series.rolling(window=4, min_periods=1).mean().shift(1)
        )
        dataframe["temp_rolling_max_2w"] = temperature_by_country.transform(
            lambda series: series.rolling(window=2, min_periods=1).max().shift(1)
        )
        dataframe["temp_rolling_max_4w"] = temperature_by_country.transform(
            lambda series: series.rolling(window=4, min_periods=1).max().shift(1)
        )

    print(f"[1.6] Added lag features for: {available_lag_columns}")
    print("[1.6] Added temperature rolling mean/max features for 2w and 4w")
    return dataframe


def add_cyclic_features_inplace(dataframe: pd.DataFrame) -> pd.DataFrame:
    if "month" in dataframe.columns:
        dataframe["month_sin"] = np.sin(2 * np.pi * dataframe["month"] / 12)
        dataframe["month_cos"] = np.cos(2 * np.pi * dataframe["month"] / 12)
        dataframe.drop(columns=["month"], inplace=True)

    if "week" in dataframe.columns:
        dataframe["week_sin"] = np.sin(2 * np.pi * dataframe["week"] / 52)
        dataframe["week_cos"] = np.cos(2 * np.pi * dataframe["week"] / 52)
        dataframe.drop(columns=["week"], inplace=True)

    return dataframe


def one_hot_encode(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    categorical_columns: list[str],
    drop_first: bool = True,
):
    x_train = pd.get_dummies(x_train, columns=categorical_columns, drop_first=drop_first)
    x_val = pd.get_dummies(x_val, columns=categorical_columns, drop_first=drop_first)
    x_test = pd.get_dummies(x_test, columns=categorical_columns, drop_first=drop_first)

    x_val = x_val.reindex(columns=x_train.columns, fill_value=0)
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0)

    print(f"[1.7] One-hot encoding (drop_first={drop_first}): {x_train.shape[1]} columns")
    return x_train, x_val, x_test


def remove_high_correlation_features(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    threshold: float = 0.85,
):
    numeric_columns = x_train.select_dtypes(include=[np.number]).columns.tolist()
    corr_matrix = x_train[numeric_columns].corr(method="pearson").abs()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    upper_triangle = corr_matrix.where(~mask)
    corr_with_target = x_train[numeric_columns].corrwith(y_train).abs()

    columns_to_drop = set()
    for column in upper_triangle.columns:
        highly_correlated = upper_triangle.index[
            upper_triangle[column] > threshold
        ].tolist()
        for other_column in highly_correlated:
            if column in columns_to_drop or other_column in columns_to_drop:
                continue
            keep_column = (
                column
                if corr_with_target.get(column, 0) >= corr_with_target.get(other_column, 0)
                else other_column
            )
            columns_to_drop.add(other_column if keep_column == column else column)

    print(f"[A.1] Removed {len(columns_to_drop)} high-correlation columns")
    return (
        x_train.drop(columns=list(columns_to_drop), errors="ignore"),
        x_val.drop(columns=list(columns_to_drop), errors="ignore"),
        x_test.drop(columns=list(columns_to_drop), errors="ignore"),
    )


def random_forest_feature_selection(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    max_features: int = 10,
):
    random_forest = RandomForestRegressor(
        n_estimators=100,
        max_depth=8,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    random_forest.fit(x_train, y_train)

    selector = SelectFromModel(
        random_forest,
        max_features=max_features,
        threshold=-np.inf,
        prefit=True,
    )
    selected_features = x_train.columns[selector.get_support()].tolist()

    print(f"[A.2] Selected {len(selected_features)} best features: {selected_features}")
    return (
        x_train[selected_features],
        x_val[selected_features],
        x_test[selected_features],
        selected_features,
    )


def scale_numeric_features(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    selected_features: list[str],
):
    binary_columns = [
        column for column in selected_features
        if x_train[column].nunique() <= 2
    ]
    numeric_to_scale = [
        column for column in selected_features
        if column not in binary_columns
    ]

    scaler = StandardScaler()
    x_train_scaled = x_train.copy()
    x_val_scaled = x_val.copy()
    x_test_scaled = x_test.copy()

    if numeric_to_scale:
        x_train_scaled[numeric_to_scale] = scaler.fit_transform(
            x_train_scaled[numeric_to_scale].astype(float)
        )
        x_val_scaled[numeric_to_scale] = scaler.transform(
            x_val_scaled[numeric_to_scale].astype(float)
        )
        x_test_scaled[numeric_to_scale] = scaler.transform(
            x_test_scaled[numeric_to_scale].astype(float)
        )

    print(f"[A.3] StandardScaler applied to {len(numeric_to_scale)} numeric columns")
    print(f"[A.3] Kept {len(binary_columns)} binary columns unchanged")
    return x_train_scaled, x_val_scaled, x_test_scaled, scaler


def remove_zero_variance_features(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
):
    zero_variance_columns = [
        column for column in x_train.columns
        if x_train[column].var() == 0
    ]
    print(f"[B.1] Removed {len(zero_variance_columns)} zero-variance columns")
    return (
        x_train.drop(columns=zero_variance_columns, errors="ignore"),
        x_val.drop(columns=zero_variance_columns, errors="ignore"),
        x_test.drop(columns=zero_variance_columns, errors="ignore"),
    )


def dropna_sync(features: pd.DataFrame, target: pd.Series):
    valid_mask = features.notna().all(axis=1)
    return (
        features[valid_mask].reset_index(drop=True),
        target[valid_mask].reset_index(drop=True),
    )


def run_pipeline(filepath, apply_iqr_capping: bool = False) -> dict:
    print("=" * 70)
    print("PREPROCESSING PIPELINE - 2 OUTPUT BRANCHES")
    print("=" * 70)

    dataframe = load_and_parse_date(filepath)
    dataframe = drop_irrelevant_columns(dataframe)
    dataframe = add_lag_and_rolling_features_global(dataframe)
    dataframe = add_cyclic_features_inplace(dataframe)
    print(f"[1.6] After lag and cyclic features: {dataframe.shape[1]} columns")

    features, target = split_features_target(dataframe)
    x_train, x_val, x_test, y_train, y_val, y_test = time_based_split(features, target)

    for split_dataframe in [x_train, x_val, x_test]:
        split_dataframe.drop(columns=["year", "date"], inplace=True, errors="ignore")

    x_train, y_train = dropna_sync(x_train, y_train)
    x_val, y_val = dropna_sync(x_val, y_val)
    x_test, y_test = dropna_sync(x_test, y_test)
    print(
        "[1.6] After lag NaN removal: "
        f"Train={x_train.shape}, Val={x_val.shape}, Test={x_test.shape}"
    )

    numeric_columns, categorical_columns, cyclic_columns = identify_column_types(x_train)
    all_numeric_columns = numeric_columns + cyclic_columns
    x_train, x_val, x_test = impute_missing(
        x_train,
        x_val,
        x_test,
        all_numeric_columns,
        categorical_columns,
    )

    if apply_iqr_capping:
        x_train, x_val, x_test = iqr_capping(
            x_train,
            x_val,
            x_test,
            numeric_columns,
        )
    else:
        print("[INFO] Skipped IQR capping for baseline")

    print("\nBranch A -> Ridge Regression")
    x_train_a, x_val_a, x_test_a = one_hot_encode(
        x_train.copy(),
        x_val.copy(),
        x_test.copy(),
        categorical_columns,
        drop_first=True,
    )
    x_train_a, x_val_a, x_test_a = remove_high_correlation_features(
        x_train_a,
        x_val_a,
        x_test_a,
        y_train,
        threshold=0.85,
    )
    x_train_a, x_val_a, x_test_a, selected_features = random_forest_feature_selection(
        x_train_a,
        x_val_a,
        x_test_a,
        y_train,
    )
    x_train_a, x_val_a, x_test_a, scaler = scale_numeric_features(
        x_train_a,
        x_val_a,
        x_test_a,
        selected_features,
    )

    print("\nBranch B -> Random Forest and XGBoost")
    x_train_b, x_val_b, x_test_b = one_hot_encode(
        x_train.copy(),
        x_val.copy(),
        x_test.copy(),
        categorical_columns,
        drop_first=False,
    )
    x_train_b, x_val_b, x_test_b = remove_zero_variance_features(
        x_train_b,
        x_val_b,
        x_test_b,
    )

    print("=" * 70)
    print("PREPROCESSING SUMMARY")
    print(f"Branch A Ridge        : {x_train_a.shape[1]} features")
    print(f"Branch B RF/XGBoost   : {x_train_b.shape[1]} features")
    print(
        f"Train={x_train_a.shape[0]:,}, "
        f"Val={x_val_a.shape[0]:,}, Test={x_test_a.shape[0]:,}"
    )
    print("=" * 70)

    return {
        "branch_A": {
            "X_train": x_train_a,
            "X_val": x_val_a,
            "X_test": x_test_a,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
            "scaler": scaler,
            "selected_features": selected_features,
        },
        "branch_B": {
            "X_train": x_train_b,
            "X_val": x_val_b,
            "X_test": x_test_b,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
        },
    }
