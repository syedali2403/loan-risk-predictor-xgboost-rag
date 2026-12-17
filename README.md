# Loan Risk Predictor with Explainable AI and Policy Q&A

An educational credit-risk prototype combining an XGBoost classifier, SHAP explanations, Streamlit UI, and optional retrieval-augmented policy Q&A.

> **Important:** This is a synthetic-data demonstration, not a lending or credit decision system. It must not be used to approve/decline real applicants. Real credit decisions require lawful, representative data, fairness testing, governance, human review and regulatory compliance.

## Features
- Generates a reproducible synthetic dataset for demonstration.
- Trains an XGBoost model and reports held-out metrics.
- Shows local feature contributions with SHAP.
- Provides a Streamlit interface for experimentation.
- Optional Gemini + ChromaDB policy Q&A over sample policy text.

## Setup
```bash
pip install -r requirements.txt
python src/train_model.py
streamlit run app.py
```

For Gemini policy Q&A, set `GEMINI_API_KEY` in your environment. Never commit API keys.
```bash
# Windows PowerShell
$env:GEMINI_API_KEY="your-key"
# macOS/Linux
export GEMINI_API_KEY="your-key"
```

The policy document in `data/sample_bank_policy.txt` is fictional and only demonstrates retrieval. Replace it with policy documents you are authorized to use.
