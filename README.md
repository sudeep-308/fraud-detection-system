# Fraud Detection Using TabTransformer

**Course:** Machine Learning – BAI503 (Dept. of AI & ML, BMSIT&M, 2026–2027)  
**Team (Section AIML-3):** Pranay P (`1TD24AI130`), Sudeep G (`1BY24AI168`), Mohamed Saqlain (`1BY25AI417`), Hemantha R C (`1BY25AI413`)  
**Submitted to:** Prof Chethana G

## Project Structure

- `ml/dataset.py` — Synthetic banking transaction generator (12,000 records, imbalanced fraud labels) and leakage-free preprocessing (`TabularPreprocessor` fitted on train split only).
- `ml/tabtransformer.py` — TabTransformer architecture (Column Embeddings, 3 Transformer Encoder blocks with 4-head Self-Attention, Continuous LayerNorm, ReLU MLP, Weighted BCE + Adam + Early Stopping on validation PR-AUC).
- `ml/train.py` — End-to-end 8-step training & evaluation pipeline comparing TabTransformer against Logistic Regression, Random Forest, and XGBoost.
- `app.py` — FastAPI backend serving live TabTransformer inference (with attention weights), threshold tuning, alert prioritisation, and evaluation metrics.
- `static/index.html` — Interactive 5-tab web dashboard.

## Quick Start

1. **Train models & generate artifacts:**
   ```bash
   python -m ml.train
   ```
2. **Start the dashboard server:**
   ```bash
   python -m uvicorn app:app --host 127.0.0.1 --port 8000
   ```
3. **Open in browser:**
   Navigate to `http://127.0.0.1:8000`
