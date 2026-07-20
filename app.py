from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Credit Card Fraud Detection App",
    layout="wide",
    initial_sidebar_state="expanded",
)


APP_DIR = Path(__file__).resolve().parent
DATASET_NAMES = ["credit_data.csv", "creditcard.csv"]
TARGET = "Class"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


st.markdown(
    """
    <style>
        html, body, .stApp, [data-testid="stAppViewContainer"] {
            color-scheme: light !important;
        }
        :root {
            --app-bg: #f3f6fb;
            --panel-bg: #ffffff;
            --text-main: #111827;
            --text-muted: #4b5563;
            --border: #d8e0ec;
            --accent: #ef4444;
            --safe: #15803d;
            --risk: #b91c1c;
        }
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stHeader"] {
            background: var(--app-bg) !important;
            color: var(--text-main) !important;
        }
        [data-testid="stSidebar"] {
            background: #ffffff !important;
            border-right: 1px solid var(--border);
        }
        h1, h2, h3, h4, h5, h6, p, label, span,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span {
            color: var(--text-main) !important;
            opacity: 1 !important;
        }
        .main-title {
            font-size: 2.35rem;
            font-weight: 850;
            color: var(--text-main);
            letter-spacing: 0;
            margin-bottom: 0.25rem;
        }
        .subtitle {
            color: var(--text-muted);
            font-size: 1rem;
            margin-bottom: 1.2rem;
        }
        .info-box {
            border: 1px solid #b8e2c8;
            background: #e8f5ee;
            color: #14532d;
            border-radius: 8px;
            padding: 0.9rem 1rem;
            margin: 1rem 0 1.1rem;
            font-weight: 700;
        }
        .warning-box {
            border: 1px solid #fecaca;
            background: #fef2f2;
            color: #991b1b;
            border-radius: 8px;
            padding: 0.9rem 1rem;
            margin: 1rem 0;
            font-weight: 700;
        }
        .result-card {
            border-radius: 8px;
            padding: 1.15rem;
            border: 1px solid var(--border);
            color: #ffffff;
            min-height: 142px;
        }
        .result-card.safe {
            background: linear-gradient(135deg, #166534, #0f766e);
        }
        .result-card.risk {
            background: linear-gradient(135deg, #991b1b, #be123c);
        }
        .result-card .label {
            color: #e5e7eb !important;
            font-size: 0.95rem;
            margin-bottom: 0.65rem;
        }
        .result-card .value {
            color: #ffffff !important;
            font-size: 2rem;
            font-weight: 850;
        }
        div[data-testid="stMetric"] {
            background: var(--panel-bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
        }
        div[data-testid="stMetric"] * {
            color: var(--text-main) !important;
            opacity: 1 !important;
        }
        div[data-testid="stFileUploaderDropzone"],
        div[data-testid="stFileUploader"] section,
        div[data-testid="stFileUploader"] div,
        div[data-testid="stNumberInput"] div[data-baseweb="input"] {
            background: #ffffff !important;
            border-color: var(--border) !important;
            color: var(--text-main) !important;
        }
        div[data-testid="stFileUploader"] *,
        div[data-testid="stFileUploaderDropzone"] *,
        div[data-testid="stNumberInput"] *,
        div[data-testid="stSlider"] *,
        div[data-testid="stSelectbox"] *,
        div[data-testid="stDataFrame"] * {
            color: var(--text-main) !important;
            -webkit-text-fill-color: var(--text-main) !important;
            opacity: 1 !important;
        }
        div[data-testid="stFileUploader"] button,
        div[data-testid="stFileUploaderDropzone"] button,
        div[data-testid="stDownloadButton"] button,
        div[data-testid="stButton"] button {
            background: #eff6ff !important;
            border: 1px solid #bfdbfe !important;
            color: #1d4ed8 !important;
            -webkit-text-fill-color: #1d4ed8 !important;
            border-radius: 8px !important;
            font-weight: 800 !important;
        }
        button[data-baseweb="tab"] p {
            color: var(--text-muted) !important;
            font-weight: 750;
        }
        button[data-baseweb="tab"][aria-selected="true"] p {
            color: var(--accent) !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def local_dataset_path() -> Path | None:
    for name in DATASET_NAMES:
        path = APP_DIR / name
        if path.exists():
            return path
    return None


@st.cache_data(show_spinner=False)
def load_csv_from_path(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_csv_from_upload(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


def validate_dataset(df: pd.DataFrame) -> list[str]:
    missing = [column for column in FEATURES + [TARGET] if column not in df.columns]
    return missing


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    for column in FEATURES + [TARGET]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=FEATURES + [TARGET])
    data[TARGET] = data[TARGET].astype(int)
    return data[FEATURES + [TARGET]]


@st.cache_data(show_spinner=False)
def make_balanced_dataset(df: pd.DataFrame, random_state: int) -> pd.DataFrame:
    legit = df[df[TARGET] == 0]
    fraud = df[df[TARGET] == 1]
    if legit.empty or fraud.empty:
        return pd.DataFrame(columns=df.columns)
    sample_size = min(len(legit), len(fraud))
    legit_sample = legit.sample(n=sample_size, random_state=random_state)
    fraud_sample = fraud.sample(n=sample_size, random_state=random_state)
    return (
        pd.concat([legit_sample, fraud_sample], axis=0)
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )


@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame, test_size: float, random_state: int):
    balanced = make_balanced_dataset(df, random_state)
    if balanced.empty or balanced[TARGET].nunique() < 2:
        raise ValueError("Dataset must contain both Class 0 and Class 1 transactions.")

    x = balanced[FEATURES]
    y = balanced[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, solver="liblinear")),
        ]
    )
    model.fit(x_train, y_train)

    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)
    train_score = model.predict_proba(x_train)[:, 1]
    test_score = model.predict_proba(x_test)[:, 1]

    metrics = {
        "train_accuracy": accuracy_score(y_train, train_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(y_test, test_pred, zero_division=0),
        "recall": recall_score(y_test, test_pred, zero_division=0),
        "f1": f1_score(y_test, test_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, test_score),
        "confusion_matrix": confusion_matrix(y_test, test_pred),
        "x_test": x_test,
        "y_test": y_test,
        "test_pred": test_pred,
        "test_score": test_score,
        "train_score": train_score,
        "balanced": balanced,
    }
    return model, metrics


def format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def plot_layout(fig, height: int = 430):
    fig.update_layout(
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#111827"),
        margin=dict(l=20, r=20, t=55, b=25),
    )
    return fig


def class_distribution_chart(df: pd.DataFrame):
    counts = df[TARGET].value_counts().rename(index={0: "Legit", 1: "Fraud"}).reset_index()
    counts.columns = ["Transaction Type", "Count"]
    fig = px.bar(
        counts,
        x="Transaction Type",
        y="Count",
        color="Transaction Type",
        text="Count",
        color_discrete_map={"Legit": "#2563eb", "Fraud": "#ef4444"},
        title="Original Class Distribution",
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(type="log", title="Count (log scale)")
    return plot_layout(fig)


def amount_distribution_chart(df: pd.DataFrame):
    sample = df.sample(min(len(df), 25000), random_state=7)
    sample = sample.copy()
    sample["Transaction Type"] = sample[TARGET].map({0: "Legit", 1: "Fraud"})
    fig = px.histogram(
        sample,
        x="Amount",
        color="Transaction Type",
        nbins=70,
        barmode="overlay",
        color_discrete_map={"Legit": "#2563eb", "Fraud": "#ef4444"},
        title="Transaction Amount Distribution",
    )
    fig.update_traces(opacity=0.72)
    return plot_layout(fig)


def confusion_matrix_chart(cm: np.ndarray):
    fig = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale=["#eff6ff", "#ef4444"],
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=["Legit", "Fraud"],
        y=["Legit", "Fraud"],
        title="Confusion Matrix",
    )
    return plot_layout(fig, height=390)


def feature_importance_chart(model: Pipeline):
    coefficients = model.named_steps["model"].coef_[0]
    importance = pd.DataFrame({"Feature": FEATURES, "Coefficient": coefficients})
    importance["Absolute Impact"] = importance["Coefficient"].abs()
    importance = importance.sort_values("Absolute Impact", ascending=False).head(12)
    fig = px.bar(
        importance.sort_values("Absolute Impact"),
        x="Coefficient",
        y="Feature",
        orientation="h",
        color="Coefficient",
        color_continuous_scale=["#2563eb", "#f8fafc", "#ef4444"],
        title="Top Logistic Regression Signals",
    )
    return plot_layout(fig)


def score_distribution_chart(metrics: dict):
    score_df = pd.DataFrame(
        {
            "Fraud Probability": metrics["test_score"],
            "Actual": pd.Series(metrics["y_test"]).map({0: "Legit", 1: "Fraud"}).to_numpy(),
        }
    )
    fig = px.histogram(
        score_df,
        x="Fraud Probability",
        color="Actual",
        nbins=40,
        barmode="overlay",
        color_discrete_map={"Legit": "#2563eb", "Fraud": "#ef4444"},
        title="Fraud Probability Distribution on Test Data",
    )
    fig.update_traces(opacity=0.75)
    return plot_layout(fig)


def sample_transaction(df: pd.DataFrame, transaction_class: int) -> pd.Series:
    rows = df[df[TARGET] == transaction_class]
    if rows.empty:
        return df.iloc[0][FEATURES]
    return rows.sample(1, random_state=11).iloc[0][FEATURES]


def predict_transaction(model: Pipeline, values: dict[str, float], threshold: float):
    row = pd.DataFrame([values], columns=FEATURES)
    probability = float(model.predict_proba(row)[0, 1])
    prediction = int(probability >= threshold)
    return prediction, probability


st.markdown('<div class="main-title">Credit Card Fraud Detection App</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Train a Logistic Regression fraud detector, explore the class imbalance, review model performance, and predict suspicious transactions.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Dataset")
    local_path = local_dataset_path()
    uploaded_file = st.file_uploader("Upload credit card CSV", type=["csv"])
    if local_path:
        st.caption(f"Default dataset loaded from `{local_path.name}`.")
    else:
        st.caption("Place `credit_data.csv` or `creditcard.csv` beside this app, or upload the CSV.")

    st.header("Training")
    test_size = st.slider("Test data size", 0.10, 0.40, 0.20, 0.05)
    random_state = st.number_input("Random state", min_value=0, max_value=9999, value=2, step=1)
    threshold = st.slider("Fraud probability threshold", 0.10, 0.90, 0.50, 0.05)

if uploaded_file is not None:
    raw_df = load_csv_from_upload(uploaded_file)
    dataset_name = uploaded_file.name
elif local_path is not None:
    raw_df = load_csv_from_path(str(local_path))
    dataset_name = local_path.name
else:
    st.markdown(
        '<div class="warning-box">Dataset not found. Upload your Kaggle credit card CSV to start the app.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

missing_columns = validate_dataset(raw_df)
if missing_columns:
    st.error(f"Missing required columns: {', '.join(missing_columns)}")
    st.stop()

df = clean_dataset(raw_df)
if df.empty:
    st.error("No usable rows were found after cleaning the dataset.")
    st.stop()

st.markdown(
    f'<div class="info-box">Dataset loaded: {dataset_name} | Rows: {len(df):,} | Columns: {df.shape[1]}</div>',
    unsafe_allow_html=True,
)

class_counts = df[TARGET].value_counts()
fraud_count = int(class_counts.get(1, 0))
legit_count = int(class_counts.get(0, 0))
fraud_rate = fraud_count / len(df) if len(df) else 0

try:
    model, metrics = train_model(df, test_size, int(random_state))
except ValueError as exc:
    st.error(str(exc))
    st.stop()

balanced = metrics["balanced"]

metric_cols = st.columns(4)
metric_cols[0].metric("Total Transactions", f"{len(df):,}")
metric_cols[1].metric("Fraud Cases", f"{fraud_count:,}", f"{fraud_rate * 100:.3f}%")
metric_cols[2].metric("Test Accuracy", format_percent(metrics["test_accuracy"]))
metric_cols[3].metric("Recall", format_percent(metrics["recall"]))

tabs = st.tabs(["Predict", "Model Results", "Graphs", "Batch Check", "Dataset"])

with tabs[0]:
    left, right = st.columns([1.1, 0.9])

    with left:
        st.subheader("Enter Transaction Details")
        preset = st.selectbox(
            "Quick fill sample",
            ["Dataset median", "Random legit transaction", "Random fraud transaction"],
        )

        if preset == "Random legit transaction":
            defaults = sample_transaction(df, 0)
        elif preset == "Random fraud transaction":
            defaults = sample_transaction(df, 1)
        else:
            defaults = df[FEATURES].median()

        entered_values = {}
        top_a, top_b = st.columns(2)
        entered_values["Time"] = top_a.number_input(
            "Time",
            value=float(defaults["Time"]),
            format="%.4f",
            help="Seconds passed from the first transaction in the dataset.",
        )
        top_a.caption("Time matters because fraud patterns can change by transaction timing in this Kaggle dataset.")
        entered_values["Amount"] = top_b.number_input(
            "Amount",
            min_value=0.0,
            value=float(max(defaults["Amount"], 0.0)),
            format="%.4f",
        )

        with st.expander("Advanced PCA Feature Values (V1 - V28)", expanded=False):
            for row_start in range(1, 29, 2):
                col_a, col_b = st.columns(2)
                first = f"V{row_start}"
                second = f"V{row_start + 1}"
                entered_values[first] = col_a.number_input(first, value=float(defaults[first]), format="%.6f")
                if second in FEATURES:
                    entered_values[second] = col_b.number_input(second, value=float(defaults[second]), format="%.6f")

        entered_values = {feature: entered_values[feature] for feature in FEATURES}

    with right:
        st.subheader("Prediction Result")
        prediction, probability = predict_transaction(model, entered_values, threshold)
        card_class = "risk" if prediction == 1 else "safe"
        label = "Fraudulent Transaction" if prediction == 1 else "Legit Transaction"
        st.markdown(
            f"""
            <div class="result-card {card_class}">
                <div class="label">Model Decision</div>
                <div class="value">{label}</div>
                <div class="label">Fraud Probability: {probability * 100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.metric("Decision Threshold", f"{threshold:.2f}")
        st.caption("This is an educational ML project, not a real banking fraud approval system.")

with tabs[1]:
    st.subheader("Model Performance")
    performance = pd.DataFrame(
        [
            ["Training Accuracy", format_percent(metrics["train_accuracy"])],
            ["Test Accuracy", format_percent(metrics["test_accuracy"])],
            ["Precision", format_percent(metrics["precision"])],
            ["Recall", format_percent(metrics["recall"])],
            ["F1 Score", format_percent(metrics["f1"])],
            ["ROC AUC", format_percent(metrics["roc_auc"])],
        ],
        columns=["Metric", "Value"],
    )
    st.dataframe(performance, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(
            confusion_matrix_chart(metrics["confusion_matrix"]),
            use_container_width=True,
            key="model_results_confusion_matrix",
        )
    with col_b:
        st.plotly_chart(
            feature_importance_chart(model),
            use_container_width=True,
            key="model_results_feature_importance",
        )

    st.caption(
        "The model follows the notebook idea: the majority legit class is under-sampled to match fraud cases before training."
    )

with tabs[2]:
    st.subheader("Graphs")
    graph_choice = st.radio(
        "Choose graph",
        ["Class Distribution", "Amount Distribution", "Model Score Distribution", "Feature Importance"],
        horizontal=True,
    )

    if graph_choice == "Class Distribution":
        st.plotly_chart(class_distribution_chart(df), use_container_width=True, key="graphs_class_distribution")
    elif graph_choice == "Amount Distribution":
        st.plotly_chart(amount_distribution_chart(df), use_container_width=True, key="graphs_amount_distribution")
    elif graph_choice == "Model Score Distribution":
        st.plotly_chart(score_distribution_chart(metrics), use_container_width=True, key="graphs_score_distribution")
    else:
        st.plotly_chart(feature_importance_chart(model), use_container_width=True, key="graphs_feature_importance")

with tabs[3]:
    st.subheader("Batch Transaction Check")
    st.caption("Upload a CSV with Time, V1-V28, and Amount columns. Class is optional.")
    batch_file = st.file_uploader("Upload batch CSV", type=["csv"], key="batch_upload")

    if batch_file is not None:
        batch_df = pd.read_csv(batch_file)
        missing_batch = [column for column in FEATURES if column not in batch_df.columns]
        if missing_batch:
            st.error(f"Batch CSV missing columns: {', '.join(missing_batch)}")
        else:
            batch_features = batch_df[FEATURES].apply(pd.to_numeric, errors="coerce")
            valid_mask = batch_features.notna().all(axis=1)
            scores = np.full(len(batch_df), np.nan)
            predictions = np.full(len(batch_df), -1)
            if valid_mask.any():
                scores[valid_mask] = model.predict_proba(batch_features[valid_mask])[:, 1]
                predictions[valid_mask] = (scores[valid_mask] >= threshold).astype(int)

            result_df = batch_df.copy()
            result_df["Fraud Probability"] = scores
            result_df["Prediction"] = pd.Series(predictions).map({0: "Legit", 1: "Fraud", -1: "Invalid row"})
            st.dataframe(result_df.head(200), use_container_width=True)

            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Batch Predictions",
                data=csv_bytes,
                file_name="credit_card_fraud_predictions.csv",
                mime="text/csv",
            )
    else:
        st.info("Upload a batch CSV to score many transactions together.")

with tabs[4]:
    st.subheader("Dataset Preview")
    data_cols = st.columns(4)
    data_cols[0].metric("Legit", f"{legit_count:,}")
    data_cols[1].metric("Fraud", f"{fraud_count:,}")
    data_cols[2].metric("Balanced Rows Used", f"{len(balanced):,}")
    data_cols[3].metric("Missing Values", f"{int(raw_df.isna().sum().sum()):,}")

    st.dataframe(df.head(300), use_container_width=True)

    with st.expander("Class-wise Average Values"):
        st.dataframe(df.groupby(TARGET)[FEATURES].mean(), use_container_width=True)
