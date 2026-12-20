# Credit Card Fraud Detection

An end-to-end machine learning project for detecting fraudulent credit card transactions, built with Python, scikit-learn, imbalanced-learn, Optuna, XGBoost, CatBoost, and deployed with both **Gradio** and **Streamlit** (with Docker support).

Fraud drains billions of dollars each year as attack methods continue to evolve. Detecting and stopping fraudulent transactions in real time is both smarter and far more cost-effective than post-fraud recovery.

---

## Features

- **End-to-End Preprocessing & Imbalance Handling**: Data cleaning, stratified splitting, `MinMaxScaler` normalization (leak-free), Recursive Feature Elimination (`RFE`), and comparison of **SMOTE**, **Random Under-Sampling (RUS)**, and **Random Over-Sampling (ROS)**.
- **Multi-Model Training & Hyperparameter Tuning**: Tuned with **Optuna** across **XGBoost**, **CatBoost**, and **Random Forest** to optimize F1-score, precision, and recall.
- **Interactive Web Apps**:
  - **Gradio App** (`FinalVersion.py`) with model selection (`XGBoost`, `CatBoost`, `RandomF(bestRecall)`) and one-click sample filling for fraud/non-fraud transactions.
  - **Streamlit App** (`streamlit.py`) featuring global fraud loss metrics, sample randomization, and interactive transaction prediction.
- **Containerized Deployment**: Includes a dedicated Docker repository for reproducible deployment.

---

## Dataset & Preprocessing Pipeline

The training pipeline in [`preprocessing.ipynb`](preprocessing.ipynb) uses the Credit Card Fraud Detection dataset (`284,807` transactions, `31` columns: `Time`, anonymized PCA features `V1`–`V28`, `Amount`, and binary target `Class`). A smaller sample (`creditcard_small.csv`) is included in the repository for app testing and random sample population.

1. **Data Cleaning**: Verified `0` missing values and removed `1,081` exact duplicate rows (`283,726` unique transactions remaining: `283,253` non-fraud and `473` fraud, ~`0.17%` minority class).
2. **Stratified Train-Test Split**: `80/20` split (`226,980` train: `226,602` normal / `378` fraud; `56,746` test: `56,651` normal / `95` fraud) with `random_state=42` to preserve class proportions and prevent data leakage.
3. **Feature Scaling**: `MinMaxScaler` fit exclusively on `X_train` and applied to `X_test` (exported as `scaler.pkl`).
4. **Resampling Strategies Evaluated**:
   - **SMOTE**: Balanced training set to `226,602` samples per class.
   - **Random Under-Sampling (RUS)**: Balanced training set to `378` samples per class.
   - **Random Over-Sampling (ROS)**: Balanced training set to `226,602` samples per class.
5. **Feature Selection**: Tested `RFE` (`n_features_to_select=15`) with a `RandomForestClassifier`; retaining all `30` features yielded higher F1 scores.
6. **Hyperparameter Tuning**: Used **Optuna** (`20–50` trials per experiment) to tune `XGBoost` (with `aucpr` evaluation and early stopping) and `RandomForestClassifier`, plus threshold tuning (`0.2`, `0.3`, `0.5`, `0.6`).

---

## Models & Performance

Evaluated on the held-out test set (`56,746` transactions: `56,651` Normal, `95` Fraud):

| Model | Resampling | Threshold | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) | Accuracy | Saved Artifact |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **XGBoost** *(Best Overall)* | ROS | `0.3` | **0.93** (0.9268) | 0.80 | **0.86** (0.8588) | **99.96%** | `fraud_model.pkl` |
| **CatBoost** (`depth=10, lr=0.05`) | ROS | `0.5` | 0.90 | 0.80 | 0.85 | 99.95% | `fraud_model_Cat.pkl` |
| **Random Forest** *(Best Recall)* | RUS | `0.5` | 0.08 | **0.87** | 0.15 | 98.35% | `fraud_model_RF.pkl` |

### Additional Experiments in Notebook
- **Random Forest (SMOTE, `max_depth=46, n_estimators=45`)**: Precision `0.91` (0.9146), Recall `0.79` (0.7895), F1 `0.85` (0.8475).
- **Random Forest (Scaled only, no resampling, `max_depth=47, n_estimators=45`)**: Precision `0.97` (0.9714), Recall `0.72` (0.7158), F1 `0.82` (0.8242).

### Model Comparison Charts

![F1 Score Comparison](images/F1.png)
![Precision Comparison](images/precision.png)
![Recall Comparison](images/REcall.png)

---

## Project Structure

```text
Credit-Card-Fraud_Detection/
├── FinalVersion.py          # Main Gradio web application (XGBoost, CatBoost, Random Forest)
├── firstEdition.py          # Initial Gradio demo (Random Forest & XGBoost)
├── streamlit.py             # Streamlit web application
├── preprocessing.ipynb      # Full EDA, preprocessing, resampling, Optuna tuning & training notebook
├── creditcard_small.csv     # Sample dataset used by the apps for random row filling
├── fraud_model.pkl          # Trained XGBoost model (ROS, threshold 0.3)
├── fraud_model_Cat.pkl      # Trained CatBoost model (ROS)
├── fraud_model_RF.pkl       # Trained Random Forest model (RUS, high recall)
├── scaler.pkl               # Fitted MinMaxScaler
├── requirements.txt         # Python dependencies
├── images/                  # Model comparison charts (F1.png, precision.png, REcall.png)
└── readme.md                # Project documentation
```

---

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/MohammadDaadour/Credit-Card-Fraud_Detection
cd Credit-Card-Fraud_Detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `requirements.txt` includes `gradio`, `pandas`, `lightgbm`, `optuna`, `scikit-learn`, `xgboost`, and `catboost`. If you run the Streamlit app locally, also install `streamlit` (`pip install streamlit`). If you re-run `preprocessing.ipynb`, also ensure `imbalanced-learn`, `matplotlib`, and `seaborn` are installed.

### 3. Run Locally

- **Gradio App** (launches on `http://0.0.0.0:7860`):
  ```bash
  python FinalVersion.py
  ```
- **Streamlit App**:
  ```bash
  streamlit run streamlit.py
  ```

### 4. Live Deployments

- **Streamlit App**: [Live on Streamlit Cloud](https://credit-card-frauddetectionmycopy-uxsrpasyytyvntoqpslndw.streamlit.app/)
- **Gradio App**: [Live on Hugging Face Spaces](https://huggingface.co/spaces/Abdo-sudo/Fraud_Detection_project)

### 5. Docker

To build and run using Docker, use the companion Docker repository:
- **Docker Repository**: [Abdo-su-do/Fraud_project_Docker](https://github.com/Abdo-su-do/Fraud_project_Docker)

```bash
docker build -t USERNAME/fraud-detector .
```

---

## License

This project is licensed under the MIT License.
