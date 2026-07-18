import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(page_title="Fraud Detection", page_icon="🔍", layout="wide")

NAVY  = "#1B2A4A"
CORAL = "#E8604C"
ICE   = "#EAF2F5"

# ── Load saved artifacts (cached so they load once, not per interaction) ───
@st.cache_resource
def load_artifacts():
    model          = joblib.load("models/fraud_xgb_model.pkl")
    encoder        = joblib.load("models/type_encoder.pkl")
    num_cols       = joblib.load("models/num_cols.pkl")
    feature_names  = joblib.load("models/feature_names.pkl")
    best_threshold = joblib.load("models/best_threshold.pkl")
    return model, encoder, num_cols, feature_names, best_threshold

model, encoder, num_cols, feature_names, best_threshold = load_artifacts()

TXN_TYPES = list(encoder.categories_[0])


# ── Feature engineering — must mirror the notebook exactly ─────────────────
def engineer_features(step, txn_type, amount, old_org, new_org, old_dest, new_dest):
    error_balance_org  = new_org - (old_org - amount)
    error_balance_dest = new_dest - (old_dest + amount)
    amount_to_balance_ratio = amount / (old_org + 1)

    row = {
        "step": step,
        "type": txn_type,
        "amount": amount,
        "oldbalanceOrg": old_org,
        "newbalanceOrig": new_org,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
        "error_balance_org": error_balance_org,
        "error_balance_dest": error_balance_dest,
        "amount_to_balance_ratio": amount_to_balance_ratio,
        "is_zero_old_org": int(old_org == 0),
        "is_zero_old_dest": int(old_dest == 0),
        "is_zero_new_org": int(new_org == 0),
        "is_zero_new_dest": int(new_dest == 0),
    }
    return pd.DataFrame([row])


def encode_row(df_row):
    """Apply the fitted OneHotEncoder + assemble the same column order used in training."""
    type_enc = encoder.transform(df_row[["type"]])
    X_enc = np.hstack([df_row[num_cols].values, type_enc])
    return X_enc


def predict(df_row):
    X_enc = encode_row(df_row)
    prob = model.predict_proba(X_enc)[:, 1][0]
    pred = int(prob >= best_threshold)
    return prob, pred, X_enc


# ── Sidebar ──────────────────────────────────────────────────────────────
st.sidebar.title("🔍 Fraud Detection")
st.sidebar.markdown(
    "XGBoost model trained on synthetic mobile-money transactions "
    "Flags transactions using a tuned decision threshold "
    f"of **{best_threshold:.2f}** (optimised for F1, not the default 0.50)."
)
st.sidebar.markdown("---")
mode = st.sidebar.radio("Mode", ["Single transaction", "Batch (CSV upload)"])
st.sidebar.markdown("---")
st.sidebar.caption(
    "⚠️ Trained on synthetic data for portfolio purposes — "
    "not a production fraud system."
)

st.title("Fraud Detection Dashboard")

# ── Single transaction mode ─────────────────────────────────────────────
if mode == "Single transaction":
    st.subheader("Enter transaction details")

    col1, col2 = st.columns(2)
    with col1:
        step = st.number_input("Time step", min_value=0, value=100)
        txn_type = st.selectbox("Transaction type", TXN_TYPES)
        amount = st.number_input("Amount", min_value=0.0, value=5000.0, step=100.0)
        old_org = st.number_input("Origin — old balance", min_value=0.0, value=10000.0, step=100.0)
    with col2:
        new_org = st.number_input("Origin — new balance", min_value=0.0, value=5000.0, step=100.0)
        old_dest = st.number_input("Destination — old balance", min_value=0.0, value=0.0, step=100.0)
        new_dest = st.number_input("Destination — new balance", min_value=0.0, value=5000.0, step=100.0)

    if st.button("Predict", type="primary"):
        row = engineer_features(step, txn_type, amount, old_org, new_org, old_dest, new_dest)
        prob, pred, X_enc = predict(row)

        c1, c2, c3 = st.columns(3)
        c1.metric("Fraud probability", f"{prob*100:.2f}%")
        c2.metric("Decision threshold", f"{best_threshold*100:.0f}%")
        c3.metric("Verdict", "🚨 FRAUD" if pred else "✅ Legitimate")

        st.markdown("---")
        st.subheader("Why the model made this call (SHAP)")

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_enc)

        explanation = shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=X_enc[0],
            feature_names=feature_names,
        )
        fig = plt.figure(figsize=(9, 5))
        shap.plots.waterfall(explanation, max_display=10, show=False)
        st.pyplot(fig, bbox_inches="tight")
        plt.close(fig)

        with st.expander("See engineered feature values"):
            st.dataframe(row.T.rename(columns={0: "value"}))

# ── Batch mode ───────────────────────────────────────────────────────────
else:
    st.subheader("Upload a CSV of transactions")
    st.caption(
        "Required columns: step, type, amount, oldbalanceOrg, newbalanceOrig, "
        "oldbalanceDest, newbalanceDest"
    )

    uploaded = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        required = ["step", "type", "amount", "oldbalanceOrg",
                    "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
        missing = [c for c in required if c not in raw.columns]

        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            rows = []
            for _, r in raw.iterrows():
                rows.append(engineer_features(
                    r["step"], r["type"], r["amount"],
                    r["oldbalanceOrg"], r["newbalanceOrig"],
                    r["oldbalanceDest"], r["newbalanceDest"]
                ))
            df_eng = pd.concat(rows, ignore_index=True)

            X_enc = encode_row(df_eng)
            probs = model.predict_proba(X_enc)[:, 1]
            preds = (probs >= best_threshold).astype(int)

            result = raw.copy()
            result["fraud_probability"] = probs.round(4)
            result["predicted_fraud"] = preds

            n_flagged = preds.sum()
            st.success(f"Scored {len(result):,} transactions — {n_flagged:,} flagged as fraud.")

            st.dataframe(
                result.sort_values("fraud_probability", ascending=False),
                use_container_width=True,
            )

            st.download_button(
                "Download scored results as CSV",
                result.to_csv(index=False).encode("utf-8"),
                "scored_transactions.csv",
                "text/csv",
            )
