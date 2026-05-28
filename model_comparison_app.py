from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import METRIC_DIR, PREDICTION_DIR


st.set_page_config(
    page_title="Model Comparison",
    page_icon="M",
    layout="wide",
)


METRIC_FILE = METRIC_DIR / "model_comparison.csv"


@st.cache_data
def load_metrics(path: Path) -> pd.DataFrame:
    metrics = pd.read_csv(path)
    return metrics.sort_values("rmse").reset_index(drop=True)


@st.cache_data
def load_predictions(model_name: str) -> pd.DataFrame | None:
    prediction_file = PREDICTION_DIR / f"{model_name}.csv"
    if not prediction_file.exists():
        return None
    return pd.read_csv(prediction_file)


def format_model_name(model_name: str) -> str:
    return model_name.replace("_", " ").title()


def plot_metric_bar(
    metrics: pd.DataFrame,
    metric_name: str,
    title: str,
    lower_is_better: bool,
):
    ordered = metrics.sort_values(metric_name, ascending=lower_is_better)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#2f80ed", "#27ae60", "#f2994a", "#9b51e0", "#eb5757"]
    bars = ax.bar(
        ordered["model"].map(format_model_name),
        ordered[metric_name],
        color=colors[: len(ordered)],
    )

    ax.set_title(title, fontsize=13, pad=12)
    ax.set_ylabel(metric_name.upper())
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", rotation=15)

    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(predictions: pd.DataFrame, model_name: str):
    sample = predictions.head(120).copy()

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(sample.index, sample["actual"], label="Actual", linewidth=2.2, color="#111827")
    ax.plot(
        sample.index,
        sample["predicted"],
        label="Predicted",
        linewidth=2.2,
        color="#2f80ed",
        alpha=0.9,
    )

    ax.set_title(f"Actual vs Predicted - {format_model_name(model_name)}", fontsize=13, pad=12)
    ax.set_xlabel("Sample")
    ax.set_ylabel("Heat related admissions")
    ax.grid(alpha=0.25)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def plot_prediction_scatter(predictions: pd.DataFrame, model_name: str):
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.scatter(
        predictions["actual"],
        predictions["predicted"],
        alpha=0.45,
        s=22,
        color="#2f80ed",
        edgecolors="none",
    )

    min_value = min(predictions["actual"].min(), predictions["predicted"].min())
    max_value = max(predictions["actual"].max(), predictions["predicted"].max())
    ax.plot([min_value, max_value], [min_value, max_value], color="#eb5757", linewidth=2)

    ax.set_title(f"Prediction Fit - {format_model_name(model_name)}", fontsize=13, pad=12)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def main() -> None:
    st.title("Model Comparison")

    if not METRIC_FILE.exists():
        st.error("Chua co file metrics. Hay chay `python main.py` truoc.")
        st.stop()

    metrics = load_metrics(METRIC_FILE)
    best_model = metrics.iloc[0]

    st.caption("So sanh cac model dua tren ket qua trong `outputs/metrics/model_comparison.csv`.")

    metric_columns = st.columns(4)
    metric_columns[0].metric("Best model", format_model_name(best_model["model"]))
    metric_columns[1].metric("Best RMSE", f"{best_model['rmse']:.4f}")
    metric_columns[2].metric("MAE", f"{best_model['mae']:.4f}")
    metric_columns[3].metric("R2", f"{best_model['r2']:.4f}")

    st.subheader("Metrics Table")
    display_metrics = metrics.copy()
    display_metrics["model"] = display_metrics["model"].map(format_model_name)
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)

    st.subheader("Metric Charts")
    left_column, middle_column, right_column = st.columns(3)
    with left_column:
        st.pyplot(plot_metric_bar(metrics, "mae", "MAE - lower is better", True))
    with middle_column:
        st.pyplot(plot_metric_bar(metrics, "rmse", "RMSE - lower is better", True))
    with right_column:
        st.pyplot(plot_metric_bar(metrics, "r2", "R2 - higher is better", False))

    st.subheader("Prediction Detail")
    selected_model = st.selectbox(
        "Model",
        metrics["model"].tolist(),
        format_func=format_model_name,
    )
    predictions = load_predictions(selected_model)

    if predictions is None:
        st.warning(f"Khong tim thay prediction file cho model `{selected_model}`.")
        st.stop()

    detail_left, detail_right = st.columns([1.25, 1])
    with detail_left:
        st.pyplot(plot_actual_vs_predicted(predictions, selected_model))
    with detail_right:
        st.pyplot(plot_prediction_scatter(predictions, selected_model))

    st.subheader("Prediction Samples")
    st.dataframe(predictions.head(30), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
