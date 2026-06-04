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


def get_target_for_split(processed_data: dict, selected_split: str) -> pd.Series:
    branch_data = processed_data["branch_B"] if "branch_B" in processed_data else next(iter(processed_data.values()))
    target_name = "y_test" if selected_split == "X_test" else "y_val"
    return branch_data[target_name]


def build_feature_editor_data(processed_data: dict, selected_split: str, row_index: int) -> pd.DataFrame:
    feature_rows = []
    seen_features = set()

    for branch_name, branch_data in processed_data.items():
        features = branch_data[selected_split]
        for feature_name in features.columns:
            if feature_name in seen_features:
                continue
            seen_features.add(feature_name)
            feature_rows.append(
                {
                    "feature": feature_name,
                    "branch_source": branch_name,
                    "sample_0_reference": features.iloc[0][feature_name],
                    "selected_sample": features.iloc[row_index][feature_name],
                    "manual_value": "",
                }
            )

    return pd.DataFrame(feature_rows)


def parse_manual_values(editor_data: pd.DataFrame) -> dict:
    manual_values = {}
    for _, row in editor_data.iterrows():
        raw_value = row["manual_value"]
        if pd.isna(raw_value) or str(raw_value).strip() == "":
            continue

        try:
            manual_values[row["feature"]] = float(raw_value)
        except ValueError:
            st.warning(f"Gia tri `{raw_value}` cua feature `{row['feature']}` khong hop le, da bo qua.")

    return manual_values


def build_model_input(
    branch_features: pd.DataFrame,
    row_index: int,
    manual_values: dict,
) -> pd.DataFrame:
    input_row = branch_features.iloc[[row_index]].copy()
    for feature_name, value in manual_values.items():
        if feature_name in input_row.columns:
            input_row.loc[input_row.index[0], feature_name] = value
    return input_row


def predict_all_models(
    models: list[str],
    processed_data: dict,
    selected_split: str,
    row_index: int,
    manual_values: dict,
    actual_value: float,
    metrics: pd.DataFrame | None,
) -> pd.DataFrame:
    metric_lookup = {}
    if metrics is not None:
        metric_lookup = metrics.set_index("model").to_dict(orient="index")

    rows = []
    for model_name in models:
        model_bundle = load_model(model_name)
        branch_name = model_bundle["branch"]
        branch_features = processed_data[branch_name][selected_split]
        input_row = build_model_input(branch_features, row_index, manual_values)
        prediction = float(model_bundle["model"].predict(input_row)[0])
        residual = actual_value - prediction
        absolute_error = abs(residual)
        model_metrics = metric_lookup.get(model_name, {})

        rows.append(
            {
                "model": format_model_name(model_name),
                "branch": branch_name,
                "prediction": prediction,
                "actual_selected_sample": actual_value,
                "residual": residual,
                "absolute_error": absolute_error,
                "sample_rmse": absolute_error,
                "model_rmse": model_metrics.get("rmse"),
                "model_r2": model_metrics.get("r2"),
            }
        )

    return pd.DataFrame(rows).sort_values("prediction").reset_index(drop=True)


def main() -> None:
    st.title("Heat Related Admissions Prediction")

    if not DATA_FILE.exists():
        st.error(f"Khong tim thay dataset: {DATA_FILE}")
        st.stop()

    models = get_available_models()
    if not models:
        st.warning("Chua co model. Hay chay `python main.py` truoc khi mo Streamlit.")
        st.stop()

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

    st.subheader("Model Metrics")
    if metrics is not None:
        display_metrics = metrics.copy()
        display_metrics["model"] = display_metrics["model"].map(format_model_name)
        st.dataframe(display_metrics, use_container_width=True, hide_index=True)
    else:
        st.info("Chua co file metrics.")

    processed_data = load_processed_data()
    target = get_target_for_split(processed_data, selected_split)

    row_index = st.number_input(
        "Selected sample index",
        min_value=0,
        max_value=len(target) - 1,
        value=0,
        step=1,
    )
    actual = float(target.iloc[row_index])

    st.subheader("Selected Sample")
    summary_columns = st.columns(4)
    summary_columns[0].metric("Split", "Test" if selected_split == "X_test" else "Validation")
    summary_columns[1].metric("Sample index", row_index)
    summary_columns[2].metric("Actual admissions", f"{actual:,.2f}")
    summary_columns[3].metric("Models", len(models))

    st.subheader("Manual Feature Values")
    st.caption(
        "Nhap gia tri vao cot `manual_value` de override feature. "
        "Neu de trong, app se giu gia tri hien tai cua selected sample."
    )

    feature_editor_data = build_feature_editor_data(processed_data, selected_split, row_index)
    edited_features = st.data_editor(
        feature_editor_data,
        use_container_width=True,
        hide_index=True,
        column_config={
            "feature": st.column_config.TextColumn("feature", disabled=True),
            "branch_source": st.column_config.TextColumn("branch_source", disabled=True),
            "sample_0_reference": st.column_config.NumberColumn("sample_0_reference", disabled=True),
            "selected_sample": st.column_config.NumberColumn("selected_sample", disabled=True),
            "manual_value": st.column_config.TextColumn("manual_value"),
        },
    )

    if st.button("Predict all models", type="primary"):
        manual_values = parse_manual_values(edited_features)
        prediction_results = predict_all_models(
            models=models,
            processed_data=processed_data,
            selected_split=selected_split,
            row_index=row_index,
            manual_values=manual_values,
            actual_value=actual,
            metrics=metrics,
        )

        st.subheader("Prediction Results")
        st.info(
            "`model_rmse` va `model_r2` la chi so tong quat cua model tren test set. "
            "`sample_rmse` voi mot sample bang absolute error; R2 khong co y nghia cho mot sample don le."
        )
        st.dataframe(prediction_results, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
