# Explainable & Fair Student Dropout Prediction (OULAD)

Big Data Analytics course project, MSA University. An early-warning system that predicts, **on day 60 of a course**, which students are at risk of not completing it (they will withdraw or fail). It explains each prediction with SHAP and checks that it treats student groups fairly with Fairlearn.

**Live dashboard:** https://student-dropout-msa.streamlit.app

**Dataset:** [Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open-dataset) (CC BY 4.0). It has 32,593 course registrations and a 10.66 million-row click log, 454 MB of CSV.

## Pipeline

| Step | Tool | Script |
|---|---|---|
| Ingest the 7 CSVs with explicit schemas, then data-quality report | PySpark | `src/spark_etl.py` |
| Bronze → silver: clean, de-duplicate, merge repeated click rows; click log partitioned by module | PySpark, Parquet | `src/spark_etl.py` |
| Silver → gold: per-student behaviour features up to the prediction day, plus percentile ranks within each course | PySpark (window functions) | `src/spark_etl.py` |
| Exploratory analysis | PySpark + matplotlib | `src/eda.py` |
| Baseline vs. proposed models, SHAP, fairness metrics and mitigation | scikit-learn, XGBoost, SHAP, Fairlearn | `src/train.py` |
| Scalability benchmark: pandas vs. Spark local[1/2/4] on 25–200% of the click log | PySpark, pandas | `src/scalability.py` |
| Interactive dashboard | Streamlit + Plotly | `app/streamlit_app.py` |

- **Baseline:** logistic regression on registration data only (demographics, prior attempts, credits, course).
- **Proposed:** XGBoost on the same data plus the Spark-built behaviour features. Its decision threshold is tuned on validation, and an equalized-odds post-processing step (Fairlearn `ThresholdOptimizer`) is applied to the most unequal student group.
- **Split (temporal):** train on the 2013B and 2013J courses, validate on 2014B, test on 2014J. The test set is never used to choose anything.

## Run it

You need Python 3.10–3.12 and Java 17. PySpark runs on Java 8, 11 or 17.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# download OULAD and put the 7 CSV files in data/raw/
./run_all.sh                                             # about 20 minutes on a 2-core laptop
streamlit run app/streamlit_app.py
```

All results go to `results/`: JSON metrics, CSV tables, figures and `run_log.txt`. Every run uses seed 42.

## Dashboard only

The dashboard reads only the small files in `results/`, so it runs without Spark or the raw data:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

To deploy it on Streamlit Community Cloud, choose this repository and set the main file to `app/streamlit_app.py`.
