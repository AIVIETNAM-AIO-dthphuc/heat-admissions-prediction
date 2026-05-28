import pandas as pd
from time import perf_counter

from src.config import DATA_FILE, METRIC_DIR, MODEL_DIR, PREDICTION_DIR
from src.evaluate import regression_metrics
from src.models import get_models
from src.preprocessing import run_pipeline
from src.utils import ensure_directories, save_dataframe, save_json, save_model


def train_and_evaluate() -> pd.DataFrame:
    ensure_directories([MODEL_DIR, PREDICTION_DIR, METRIC_DIR])

    processed_data = run_pipeline(DATA_FILE, apply_iqr_capping=False)

    result_rows = []
    for model_name, model in get_models().items():
        branch_name = "branch_A" if model_name == "ridge_regression" else "branch_B"
        branch_data = processed_data[branch_name]
        x_train = branch_data["X_train"]
        y_train = branch_data["y_train"]
        x_test = branch_data["X_test"]
        y_test = branch_data["y_test"]

        print(f"\nTraining {model_name}...")
        started_at = perf_counter()
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        metrics = regression_metrics(y_test, predictions)

        result_rows.append({"model": model_name, "branch": branch_name, **metrics})
        save_model(
            {
                "model": model,
                "branch": branch_name,
                "features": x_train.columns.tolist(),
            },
            MODEL_DIR / f"{model_name}.joblib",
        )
        save_json(metrics, METRIC_DIR / f"{model_name}.json")
        save_dataframe(
            pd.DataFrame(
                {
                    "actual": y_test,
                    "predicted": predictions,
                }
            ),
            PREDICTION_DIR / f"{model_name}.csv",
        )
        elapsed = perf_counter() - started_at
        print(
            f"Finished {model_name} in {elapsed:.2f}s "
            f"(RMSE={metrics['rmse']:.4f}, R2={metrics['r2']:.4f})"
        )

    results = pd.DataFrame(result_rows).sort_values("rmse")
    save_dataframe(results, METRIC_DIR / "model_comparison.csv")
    return results
