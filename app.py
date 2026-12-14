"""Air Quality EDA + ML dashboard.   Run:  python -m streamlit run app.py"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.model_selection import StratifiedKFold, cross_val_score

from utils import (
    CLASS_ORDER,
    DATA_PATH,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET,
    evaluate,
    feature_importance,
    get_models,
    load_data,
    split_data,
)

st.set_page_config(page_title="Air Quality ML", page_icon="🌫️", layout="wide")
sns.set_theme(style="whitegrid")
PALETTE = {
    "Good": "#2a9d8f",
    "Moderate": "#e9c46a",
    "Poor": "#f4a261",
    "Hazardous": "#c0392b",
}
STATUS_COLOR = {"Good": "green", "Moderate": "orange", "Poor": "orange", "Hazardous": "red"}


# ----------------------------------------------------------------- cached loaders
@st.cache_data
def get_data() -> pd.DataFrame:
    return load_data()


@st.cache_resource
def get_trained_model(name: str, test_size: float, seed: int):
    df = get_data()
    X_train, X_test, y_train, y_test = split_data(df, test_size, seed)
    model = get_models(seed)[name]
    model.fit(X_train, y_train)
    return model, X_test, y_test


@st.cache_data(show_spinner=False)
def run_comparison() -> pd.DataFrame:
    df = get_data()
    X_train, X_test, y_train, y_test = split_data(df)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in get_models().items():
        cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
        model.fit(X_train, y_train)
        res = evaluate(model, X_test, y_test)
        rows.append(
            {
                "Model": name,
                "CV macro-F1": cv_f1.mean(),
                "CV std": cv_f1.std(),
                "Test accuracy": res["accuracy"],
                "Test macro-F1": res["f1_macro"],
            }
        )
    return pd.DataFrame(rows).sort_values("CV macro-F1", ascending=False)


@st.cache_resource
def load_saved_model():
    """Load the saved model; if it is missing or incompatible, train a fresh one."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            st.warning(
                "Saved model could not be loaded (likely a scikit-learn version "
                "mismatch). Training a fresh model instead. Run `python train_model.py` "
                "to re-save it."
            )
    model, _, _ = get_trained_model("Random Forest", 0.2, RANDOM_STATE)
    return model


def plot_confusion(cm):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_ORDER,
        yticklabels=CLASS_ORDER,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return fig


def plot_importance(imp: pd.Series):
    fig, ax = plt.subplots(figsize=(6, 4))
    imp.sort_values().plot.barh(ax=ax, color="#264653")
    ax.set_xlabel("Importance")
    return fig


# ----------------------------------------------------------------- load data
if not DATA_PATH.exists():
    st.error(
        f"Dataset not found at `{DATA_PATH}`.\n\n"
        "Copy **updated_pollution_dataset.csv** into the `data` folder and refresh."
    )
    st.stop()

df = get_data()

# ----------------------------------------------------------------- sidebar
st.sidebar.title("🌫️ Air Quality ML")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "EDA", "Train a Model", "Model Comparison", "Predict"],
)
st.sidebar.caption(f"{len(df):,} rows · {len(FEATURES)} features · 4 classes")

# ================================================================= OVERVIEW
if page == "Overview":
    st.title("Air Quality Classification")
    st.write(
        "Predict the **Air Quality** category (Good / Moderate / Poor / Hazardous) "
        "from weather, pollutant and location features."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing values", int(df.isna().sum().sum()))
    c4.metric("Duplicate rows", int(df.duplicated().sum()))

    st.subheader("Sample data")
    st.dataframe(df.head(20), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Summary statistics")
        st.dataframe(df[FEATURES].describe().T.round(2), width="stretch")
    with right:
        st.subheader("Target distribution")
        counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(counts.index, counts.values, color=[PALETTE[c] for c in counts.index])
        for i, v in enumerate(counts.values):
            ax.text(i, v + 20, f"{v}\n({v / len(df):.0%})", ha="center", fontsize=9)
        ax.set_ylim(0, counts.max() * 1.2)
        ax.set_ylabel("Count")
        st.pyplot(fig)
        st.caption("Classes are imbalanced, so macro-F1 is used alongside accuracy.")

    st.subheader("Data quality notes")
    hum = int((df["Humidity"] > 100).sum())
    neg = int((df[FEATURES] < 0).sum().sum())
    st.markdown(
        f"- **Humidity > 100%:** {hum} rows (physically impossible, likely sensor error).\n"
        f"- **Negative values:** {neg} cells across all features.\n"
        "- Tree-based models are robust to these; linear/KNN models are scaled in a pipeline."
    )

# ================================================================= EDA
elif page == "EDA":
    st.title("Exploratory Data Analysis")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Distributions", "Class comparison", "Correlations", "Relationships", "Outliers"]
    )

    with tab1:
        feat = st.selectbox("Feature", FEATURES, key="dist_feat")
        by_class = st.checkbox("Split by air-quality class", value=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        if by_class:
            sns.histplot(
                data=df,
                x=feat,
                hue=TARGET,
                hue_order=CLASS_ORDER,
                palette=PALETTE,
                bins=40,
                kde=True,
                element="step",
                ax=ax,
            )
        else:
            sns.histplot(df[feat], bins=40, kde=True, color="#264653", ax=ax)
        st.pyplot(fig)
        st.write(
            f"Skewness: **{df[feat].skew():.2f}** · Mean: **{df[feat].mean():.2f}** · "
            f"Median: **{df[feat].median():.2f}**"
        )

    with tab2:
        feat = st.selectbox("Feature", FEATURES, key="box_feat")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(
            data=df,
            x=TARGET,
            y=feat,
            order=CLASS_ORDER,
            hue=TARGET,
            hue_order=CLASS_ORDER,
            palette=PALETTE,
            legend=False,
            ax=ax,
        )
        st.pyplot(fig)
        st.subheader("Mean of each feature by class")
        st.dataframe(
            df.groupby(TARGET)[FEATURES].mean().reindex(CLASS_ORDER).round(2),
            width="stretch",
        )

    with tab3:
        corr = df[FEATURES].corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        st.pyplot(fig)
        target_num = df[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)})
        st.subheader("Correlation with air-quality level (0=Good … 3=Hazardous)")
        st.bar_chart(df[FEATURES].corrwith(target_num).sort_values())

    with tab4:
        c1, c2 = st.columns(2)
        x = c1.selectbox("X axis", FEATURES, index=2)
        y = c2.selectbox("Y axis", FEATURES, index=3)
        sample = df.sample(min(2000, len(df)), random_state=RANDOM_STATE)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(
            data=sample,
            x=x,
            y=y,
            hue=TARGET,
            hue_order=CLASS_ORDER,
            palette=PALETTE,
            alpha=0.6,
            ax=ax,
        )
        st.pyplot(fig)

    with tab5:
        q1, q3 = df[FEATURES].quantile(0.25), df[FEATURES].quantile(0.75)
        iqr = q3 - q1
        mask = (df[FEATURES] < q1 - 1.5 * iqr) | (df[FEATURES] > q3 + 1.5 * iqr)
        out = pd.DataFrame(
            {"Outliers (IQR rule)": mask.sum(), "% of rows": (mask.mean() * 100).round(2)}
        )
        st.dataframe(out, width="stretch")
        st.caption(
            "Outliers are kept: extreme pollutant readings are often genuine "
            "Hazardous cases and carry signal."
        )

# ================================================================= TRAIN
elif page == "Train a Model":
    st.title("Train a Model")
    c1, c2, c3 = st.columns(3)
    name = c1.selectbox("Algorithm", list(get_models().keys()), index=3)
    test_size = c2.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    seed = c3.number_input("Random seed", value=RANDOM_STATE, step=1)

    if st.button("Train", type="primary"):
        with st.spinner("Training..."):
            model, X_test, y_test = get_trained_model(name, test_size, int(seed))
            res = evaluate(model, X_test, y_test)
            imp = feature_importance(model, X_test, y_test)

        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{res['accuracy']:.3f}")
        m2.metric("Macro F1", f"{res['f1_macro']:.3f}")
        m3.metric("Weighted F1", f"{res['f1_weighted']:.3f}")

        left, right = st.columns(2)
        with left:
            st.subheader("Confusion matrix")
            st.pyplot(plot_confusion(res["confusion_matrix"]))
        with right:
            st.subheader("Feature importance")
            st.pyplot(plot_importance(imp))

        st.subheader("Per-class report")
        rep = pd.DataFrame(res["report"]).T.loc[
            CLASS_ORDER + ["macro avg", "weighted avg"]
        ]
        st.dataframe(rep.round(3), width="stretch")

# ================================================================= COMPARISON
elif page == "Model Comparison":
    st.title("Model Comparison")
    st.write("5-fold stratified CV on the training split + hold-out test scores.")
    with st.spinner("Running cross-validation for all models..."):
        comp = run_comparison()
    st.dataframe(
        comp.style.format(
            {c: "{:.4f}" for c in comp.columns if c != "Model"}
        ).highlight_max(subset=["CV macro-F1", "Test macro-F1"], color="#cde8e4"),
        width="stretch",
        hide_index=True,
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    comp.set_index("Model")[["CV macro-F1", "Test macro-F1"]].plot.bar(
        ax=ax, color=["#264653", "#2a9d8f"]
    )
    ax.set_ylim(max(0, comp["CV macro-F1"].min() - 0.05), 1.0)
    ax.set_ylabel("Macro F1")
    plt.xticks(rotation=20)
    st.pyplot(fig)

    if METRICS_PATH.exists():
        saved = json.loads(METRICS_PATH.read_text())
        st.success(f"Model saved by `train_model.py`: **{saved['final_model']}**")
        best = saved["results"][saved["final_model"]]
        if "best_params" in best:
            st.json(best["best_params"])

# ================================================================= PREDICT
else:
    st.title("Predict Air Quality")
    model = load_saved_model()
    st.write("Set the readings below and the model will classify the air quality.")

    values = {}
    cols = st.columns(3)
    for i, f in enumerate(FEATURES):
        lo, hi = float(df[f].quantile(0.001)), float(df[f].quantile(0.999))
        default = float(df[f].median())
        step = 1.0 if f == "Population_Density" else 0.1
        values[f] = cols[i % 3].slider(f, lo, hi, default, step=step)

    if st.button("Predict", type="primary"):
        X_new = pd.DataFrame([values])[FEATURES]
        proba = model.predict_proba(X_new)[0]
        pred = CLASS_ORDER[int(np.argmax(proba))]
        color = STATUS_COLOR[pred]
        st.markdown(f"### Predicted air quality: **:{color}[{pred}]**")
        st.caption(f"Confidence: {proba.max():.1%}")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(CLASS_ORDER, proba, color=[PALETTE[c] for c in CLASS_ORDER])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        ax.invert_yaxis()
        st.pyplot(fig)

    st.divider()
    st.subheader("Batch prediction from CSV")
    up = st.file_uploader("Upload a CSV with the feature columns", type="csv")
    if up is not None:
        new = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in new.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            idx = model.predict(new[FEATURES])
            new["Predicted Air Quality"] = [CLASS_ORDER[i] for i in idx]
            st.dataframe(new, width="stretch")
            st.download_button(
                "Download predictions",
                new.to_csv(index=False).encode(),
                "predictions.csv",
                "text/csv",
            )
