# SHAP stability in customer churn prediction

Code for "How Stable Are SHAP Explanations in Customer Churn Prediction? A Cross-Model, Cross-Dataset Empirical Study".

## Data (not included; download yourself)
- `data/telco.csv`: IBM Telco Customer Churn (IBM sample-data repository, Telco-Customer-Churn.csv)
- `data/bank.csv`: Kaggle "Predicting Churn for Bank Customers" (Churn_Modelling.csv)

## Reproduce
```
pip install numpy pandas scikit-learn xgboost lightgbm shap scipy matplotlib
python src/pipeline.py telco 10     # 10 seeds x 4 models + SHAP
python src/pipeline.py bank 10
python src/analyze.py telco && python src/analyze.py bank
python src/lr_ablation.py           # LR misspecification check (Bank)
python src/make_paper_assets.py     # tables + number macros for the paper
```
Seeds 0-9 are fixed. About 8-10 minutes per dataset on 2 CPU cores.
