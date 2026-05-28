from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import DATA_FILE, METRIC_DIR, PREDICTION_DIR, TARGET_COLUMN


st.set_page_config(
    page_title="XGBoost Error Analysis",
    page_icon="E",
    layout="wide",
)


DEFAULT_MODEL = "xgboost"
PREDICTION_FILE = PREDICTION_DIR / f"{DEFAULT_MODEL}.csv"
ERROR_EXPORT_FILE = METRIC_DIR / f"{DEFAULT_MODEL}_error_analysis.csv"
ADMISSION_LABELS = ["Low admission", "Medium admission", "High admission", "Extreme admission"]


@st.cache_data
def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_test_metadata(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.sort_values(["country_code", "date"]).reset_index(drop=True)
    return data[data["year"] == 2025].reset_index(drop=True)


def build_error_dataframe(test_meta: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    if len(test_meta) != len(predictions):
        raise ValueError(
            "So dong metadata test khong khop voi prediction. "
            f"test_meta={len(test_meta)}, predictions={len(predictions)}"
        )

    error_df = test_meta.copy()
    error_df["y_true"] = predictions["actual"].to_numpy()
    error_df["y_pred"] = predictions["predicted"].to_numpy()
    error_df["residual"] = error_df["y_true"] - error_df["y_pred"]
    error_df["absolute_error"] = error_df["residual"].abs()
    error_df["error_type"] = error_df["residual"].apply(
        lambda value: "Underprediction" if value > 0 else "Overprediction"
    )

    try:
        error_df["admission_group"] = pd.qcut(
            error_df["y_true"],
            q=4,
            labels=ADMISSION_LABELS,
            duplicates="drop",
        )
    except ValueError:
        error_df["admission_group"] = pd.cut(
            error_df["y_true"],
            bins=4,
            labels=ADMISSION_LABELS,
            include_lowest=True,
        )

    return error_df


def summarize_by_group(error_df: pd.DataFrame, group_column: str) -> pd.DataFrame:
    summary = (
        error_df.groupby(group_column, observed=False)
        .agg(
            samples=("absolute_error", "size"),
            mae=("absolute_error", "mean"),
            mean_residual=("residual", "mean"),
            underprediction_rate=("residual", lambda values: (values > 0).mean()),
            overprediction_rate=("residual", lambda values: (values < 0).mean()),
            mean_actual=("y_true", "mean"),
            mean_predicted=("y_pred", "mean"),
        )
        .reset_index()
    )
    return summary.sort_values("mae", ascending=False)


def plot_bar(summary: pd.DataFrame, label_column: str, value_column: str, title: str):
    plot_data = summary.copy()
    plot_data[label_column] = plot_data[label_column].astype(str)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(plot_data[label_column], plot_data[value_column], color="#2f80ed")
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_ylabel(value_column)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", rotation=20)

    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    return fig


def plot_residual_distribution(error_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(error_df["residual"], bins=35, color="#2f80ed", alpha=0.82)
    ax.axvline(0, color="#eb5757", linewidth=2)
    ax.set_title("Residual Distribution", fontsize=13, pad=12)
    ax.set_xlabel("Residual = y_true - y_pred")
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_residual_vs_actual(error_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.scatter(
        error_df["y_true"],
        error_df["residual"],
        alpha=0.45,
        s=24,
        color="#2f80ed",
        edgecolors="none",
    )
    ax.axhline(0, color="#eb5757", linewidth=2)
    ax.set_title("Residual vs Actual Admissions", fontsize=13, pad=12)
    ax.set_xlabel("Actual heat related admissions")
    ax.set_ylabel("Residual")
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def get_worst_cases(error_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    columns = [
        "country_code",
        "region",
        "income_level",
        "month",
        "week",
        "temperature_celsius",
        "heat_wave_days",
        "air_quality_index",
        "y_true",
        "y_pred",
        "residual",
        "absolute_error",
        "error_type",
    ]
    available_columns = [column for column in columns if column in error_df.columns]
    return (
        error_df.sort_values("absolute_error", ascending=False)
        .head(top_n)[available_columns]
        .reset_index(drop=True)
    )


def write_report_notes(error_df: pd.DataFrame) -> None:
    under_rate = (error_df["residual"] > 0).mean()
    over_rate = (error_df["residual"] < 0).mean()
    mean_residual = error_df["residual"].mean()
    worst_group = summarize_by_group(error_df, "admission_group").iloc[0]
    month_summary = summarize_by_group(error_df, "month")
    worst_month = month_summary.iloc[0]
    region_summary = summarize_by_group(error_df, "region")
    worst_region = region_summary.iloc[0]

    st.subheader("Report-ready Notes")
    st.markdown(
        f"""
- Residual duoc tinh bang `y_true - y_pred`. Residual duong la underprediction,
  residual am la overprediction.
- XGBoost co mean residual la `{mean_residual:.3f}`. Ti le underprediction la
  `{under_rate:.1%}`, ti le overprediction la `{over_rate:.1%}`.
- Nhom admission co MAE cao nhat la `{worst_group['admission_group']}` voi
  MAE `{worst_group['mae']:.3f}`. Neu nhom High/Extreme co loi cao, dieu nay cho
  thay model kho du doan cac tuan co so ca nhap vien tang dot bien.
- Thang co sai so lon nhat la thang `{int(worst_month['month'])}` voi MAE
  `{worst_month['mae']:.3f}`. Neu day la mua nong, co the nhan xet rang loi tang
  trong giai doan rui ro suc khoe cao.
- Khu vuc co sai so lon nhat la `{worst_region['region']}` voi MAE
  `{worst_region['mae']:.3f}`. Sai so khac nhau giua cac khu vuc cho thay tac
  dong cua khi hau len suc khoe khong dong nhat theo boi canh dia ly va kinh te.
"""
    )


def main() -> None:
    st.title("XGBoost Error Analysis")
    st.caption(
        "Phan tich model sai o dau, sai theo kieu nao, va vi sao co the sai. "
        "Trang nay tap trung vao XGBoost vi day la model co ket qua tot nhat."
    )

    if not DATA_FILE.exists():
        st.error(f"Khong tim thay dataset: {DATA_FILE}")
        st.stop()

    if not PREDICTION_FILE.exists():
        st.error("Chua co prediction cua XGBoost. Hay chay `python main.py` truoc.")
        st.stop()

    predictions = load_predictions(PREDICTION_FILE)
    test_meta = load_test_metadata(DATA_FILE)

    try:
        error_df = build_error_dataframe(test_meta, predictions)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    error_df.to_csv(ERROR_EXPORT_FILE, index=False)

    mae = error_df["absolute_error"].mean()
    rmse = ((error_df["residual"] ** 2).mean()) ** 0.5
    mean_residual = error_df["residual"].mean()
    under_rate = (error_df["residual"] > 0).mean()

    metric_columns = st.columns(4)
    metric_columns[0].metric("MAE", f"{mae:.3f}")
    metric_columns[1].metric("RMSE", f"{rmse:.3f}")
    metric_columns[2].metric("Mean residual", f"{mean_residual:.3f}")
    metric_columns[3].metric("Underprediction rate", f"{under_rate:.1%}")

    st.info(
        "Residual > 0 nghia la model du doan thap hon thuc te. "
        "Residual < 0 nghia la model du doan cao hon thuc te. "
        "Absolute error cang lon thi mau do du doan cang kem."
    )

    st.subheader("1. Residual Analysis")
    residual_left, residual_right = st.columns(2)
    with residual_left:
        st.pyplot(plot_residual_distribution(error_df))
    with residual_right:
        st.pyplot(plot_residual_vs_actual(error_df))

    st.subheader("2. Error by Admission Level")
    admission_summary = summarize_by_group(error_df, "admission_group")
    admission_left, admission_right = st.columns([1.1, 1])
    with admission_left:
        st.dataframe(admission_summary, use_container_width=True, hide_index=True)
    with admission_right:
        st.pyplot(plot_bar(admission_summary, "admission_group", "mae", "MAE by Admission Group"))

    st.subheader("3. Error by Time")
    month_summary = summarize_by_group(error_df, "month")
    week_summary = summarize_by_group(error_df, "week")
    time_left, time_right = st.columns(2)
    with time_left:
        st.pyplot(plot_bar(month_summary.sort_values("month"), "month", "mae", "MAE by Month"))
        st.dataframe(month_summary, use_container_width=True, hide_index=True)
    with time_right:
        st.pyplot(plot_bar(week_summary.head(12), "week", "mae", "Top Weeks by MAE"))
        st.dataframe(week_summary.head(15), use_container_width=True, hide_index=True)

    st.subheader("4. Error by Region and Income Level")
    region_summary = summarize_by_group(error_df, "region")
    income_summary = summarize_by_group(error_df, "income_level")
    country_summary = summarize_by_group(error_df, "country_code")
    geo_left, geo_right = st.columns(2)
    with geo_left:
        st.pyplot(plot_bar(region_summary, "region", "mae", "MAE by Region"))
        st.dataframe(region_summary, use_container_width=True, hide_index=True)
    with geo_right:
        st.pyplot(plot_bar(income_summary, "income_level", "mae", "MAE by Income Level"))
        st.dataframe(income_summary, use_container_width=True, hide_index=True)

    st.subheader("Country-level Error")
    st.dataframe(country_summary.head(15), use_container_width=True, hide_index=True)

    st.subheader("5. Top 10 Worst Predictions")
    worst_cases = get_worst_cases(error_df, top_n=10)
    st.dataframe(worst_cases, use_container_width=True, hide_index=True)

    write_report_notes(error_df)

    st.download_button(
        "Download full XGBoost error analysis CSV",
        data=error_df.to_csv(index=False),
        file_name="xgboost_error_analysis.csv",
        mime="text/csv",
    )
    st.caption(f"CSV cung da duoc luu tai `{ERROR_EXPORT_FILE}`.")


if __name__ == "__main__":
    main()
