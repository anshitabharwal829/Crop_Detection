# 🌾 Crop & Fertilizer Recommendation System

This is a machine learning-based web application that recommends the most suitable **crop** and **fertilizer** based on real-time **soil and environmental data**. It is designed to support farmers in making informed agricultural decisions for better productivity.

---

## 🚀 Features

- **Crop recommendation** (22 crops) with the top 3 matches and a comparison of your inputs against each crop's typical range
- **Fertilizer recommendation** with the top 3 matches and grade details
- **Dosage calculator**: fertilizer quantity and 50 kg bags from your N-P-K targets and field area
- **Batch prediction** from a CSV file, with downloadable results
- **Accounts and history**: salted, hashed passwords and per-user history in SQLite
- **Models & data**: cross-validated comparison of Random Forest, XGBoost, SVM, KNN and Naive Bayes, feature importance and a dataset explorer
- Warnings when an input falls outside the training data

---

## ▶️ Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train.py        # optional: the app trains on first use otherwise
.venv/bin/streamlit run app.py
```

Create an account on the **Sign Up** tab (there is no default account).

Tests: `.venv/bin/pip install pytest && .venv/bin/python -m pytest`

---

## ⚠️ Limitations

- Accuracy figures are cross-validation on the bundled datasets, not field performance. The fertilizer data appears to be expanded from a much smaller original, so its scores are likely optimistic.
- Recommendations are decision support and do not replace a soil test or local agronomy advice.
- The login is meant for local or demo use: it has no rate limiting or password reset.

---

## 🛠️ Technologies

Python, Pandas, NumPy, scikit-learn, XGBoost, Streamlit, SQLite. The notebooks use Matplotlib and Seaborn.

---

## 📁 Project Structure


| File | Purpose |
|------|---------|
| `app.py` | Streamlit interface |
| `ml.py` | Data loading, training, prediction, input checks, dosage maths |
| `storage.py` | Accounts and history (SQLite) |
| `train.py` | Trains both models and prints the comparison |
| `tests/` | Automated tests |
| `*.csv` | Datasets |
| `crop.ipynb`, `fertilizer.ipynb` | Original exploration notebooks (the app no longer depends on them) |
| `dummy.py`, `signup.py` | Earlier drafts, not used by the app |
