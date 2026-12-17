from pathlib import Path
import os
import joblib
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Loan Risk Predictor Demo", page_icon="📊")
st.title("Loan Risk Predictor — Explainable AI Demo")
st.warning("Synthetic educational demo only. Not for real lending, eligibility, or financial decisions.")

model_path = Path("models/loan_xgboost.joblib")
if not model_path.exists():
    st.error("Model not found. Run `python src/train_model.py` first.")
    st.stop()

bundle = joblib.load(model_path)
model, features = bundle["model"], bundle["features"]

st.subheader("Applicant inputs (demonstration)")
values = {
    "annual_income": st.number_input("Annual income", 100000, 5000000, 800000, step=50000),
    "loan_amount": st.number_input("Loan amount", 50000, 5000000, 700000, step=50000),
    "credit_history_months": st.slider("Credit history (months)", 0, 240, 60),
    "debt_to_income": st.slider("Debt-to-income ratio", 0.0, 1.0, 0.35, 0.01),
    "employment_years": st.slider("Employment years", 0.0, 40.0, 5.0, 0.5),
}
row = pd.DataFrame([values], columns=features)

if st.button("Run demonstration prediction"):
    probability = float(model.predict_proba(row)[0, 1])
    st.metric("Model probability for class 1", f"{probability:.1%}")
    st.caption("Class 1 reflects the synthetic label generated for this demo, not a real approval recommendation.")
    try:
        explainer = shap.TreeExplainer(model)
        explanation = explainer(row)
        st.subheader("SHAP feature contributions")
        fig, ax = plt.subplots()
        shap.plots.waterfall(explanation[0, :, 1], show=False)
        st.pyplot(fig)
        plt.close(fig)
    except Exception as exc:
        st.info(f"SHAP explanation unavailable in this environment: {exc}")

st.divider()
st.subheader("Optional policy Q&A")
question = st.text_input("Ask about the included fictional policy")
if st.button("Search policy and answer") and question:
    if not os.getenv("GEMINI_API_KEY"):
        st.error("Set GEMINI_API_KEY in your environment to enable this optional feature.")
    else:
        try:
            from langchain_chroma import Chroma
            from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
            from langchain_core.documents import Document
            policy = Path("data/sample_bank_policy.txt").read_text(encoding="utf-8")
            docs = [Document(page_content=policy)]
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            store = Chroma.from_documents(docs, embeddings)
            matches = store.similarity_search(question, k=1)
            context = "\n".join(d.page_content for d in matches)
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
            answer = llm.invoke(
                "Answer only from this fictional policy. If it does not contain the answer, say so.\n"
                f"Policy context:\n{context}\nQuestion: {question}"
            )
            st.write(answer.content)
        except Exception as exc:
            st.error(f"Policy Q&A error: {exc}")
