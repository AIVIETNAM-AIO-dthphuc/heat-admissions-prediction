import joblib
import pandas as pd
import streamlit as st

from src.config import DATA_FILE, METRIC_DIR, MODEL_DIR, TARGET_COLUMN
from src.preprocessing import run_pipeline


EXCLUDED_MODELS = {"gradient_boosting"}


st.set_page_config(
    page_title="Heat Admissions Prediction",
    page_icon="H",
    layout="wide",
)


@st.cache_data
def load_processed_data() -> dict:
    return run_pipeline(DATA_FILE, apply_iqr_capping=False)


@st.cache_resource
def load_model(model_name: str):
    return joblib.load(MODEL_DIR / f"{model_name}.joblib")


def get_available_models() -> list[str]:
    return sorted(
        path.stem for path in MODEL_DIR.glob("*.joblib")
        if path.stem not in EXCLUDED_MODELS
    )


def load_metric_table() -> pd.DataFrame | None:
    metrics_file = METRIC_DIR / "model_comparison.csv"
    if not metrics_file.exists():
        return None
    metrics = pd.read_csv(metrics_file)
    metrics = metrics[~metrics["model"].isin(EXCLUDED_MODELS)]
    return metrics.sort_values("rmse").reset_index(drop=True)


def get_default_model_name(models: list[str]) -> str | None:
    metrics = load_metric_table()
    if metrics is None or metrics.empty:
        return models[0] if models else None

    best_model = metrics.iloc[0]["model"]
    return best_model if best_model in models else models[0]


def format_model_name(model_name: str) -> str:
    return model_name.replace("_", " ").title()


def main() -> None:
    st.title("Heat Related Admissions Prediction")

    if not DATA_FILE.exists():
        st.error(f"Khong tim thay dataset: {DATA_FILE}")
        st.stop()

    models = get_available_models()
    if not models:
        st.warning("Chua co model. Hay chay `python main.py` truoc khi mo Streamlit.")
        st.stop()

    default_model = get_default_model_name(models)
    selected_model = st.sidebar.selectbox(
        "Model",
        models,
        index=models.index(default_model),
        format_func=format_model_name,
    )
    selected_split = st.sidebar.selectbox(
        "Split",
        ["X_test", "X_val"],
        format_func=lambda value: "Test set" if value == "X_test" else "Validation set",
    )

    metrics = load_metric_table()
    if metrics is not None and not metrics.empty:
        best_row = metrics.iloc[0]
        top_columns = st.columns(4)
        top_columns[0].metric("Best model", format_model_name(best_row["model"]))
        top_columns[1].metric("Best RMSE", f"{best_row['rmse']:.4f}")
        top_columns[2].metric("Best MAE", f"{best_row['mae']:.4f}")
        top_columns[3].metric("Best R2", f"{best_row['r2']:.4f}")

    left_column, right_column = st.columns([2, 1])
    with left_column:
        model_bundle = load_model(selected_model)
        processed_data = load_processed_data()
        branch_name = model_bundle["branch"]
        branch_data = processed_data[branch_name]

        features = branch_data[selected_split]
        target_name = "y_test" if selected_split == "X_test" else "y_val"
        target = branch_data[target_name]

        row_index = st.number_input(
            "Sample index",
            min_value=0,
            max_value=len(features) - 1,
            value=0,
            step=1,
        )
        input_row = features.iloc[[row_index]]

        st.subheader("Selected Sample")
        summary_columns = st.columns(4)
        summary_columns[0].metric("Split", "Test" if selected_split == "X_test" else "Validation")
        summary_columns[1].metric("Sample index", row_index)
        summary_columns[2].metric("Branch", branch_name)
        summary_columns[3].metric("Feature count", input_row.shape[1])

        st.subheader("Feature Values")
        st.dataframe(input_row.T.rename(columns={row_index: "value"}), use_container_width=True)

    with right_column:
        st.subheader("Model Metrics")
        if metrics is not None:
            display_metrics = metrics.copy()
            display_metrics["model"] = display_metrics["model"].map(format_model_name)
            st.dataframe(display_metrics, use_container_width=True, hide_index=True)
        else:
            st.info("Chua co file metrics.")

        if st.button("Predict", type="primary"):
            model = model_bundle["model"]
            prediction = model.predict(input_row)[0]
            actual = target.iloc[row_index]
            error = abs(actual - prediction)

            st.subheader("Prediction Result")
            st.metric("Predicted admissions", f"{prediction:,.2f}")
            st.metric("Actual admissions", f"{actual:,.2f}")
            st.metric("Absolute error", f"{error:,.2f}")


if __name__ == "__main__":
    main()
