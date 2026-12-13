#!/usr/bin/env bash
# Reproduces every result. Put the 7 OULAD CSV files in data/raw/ first.
set -euo pipefail
python src/spark_etl.py                        # bronze -> silver -> gold (day 60)
python src/eda.py                              # descriptive statistics + EDA figures
python src/train.py                            # baseline vs proposed, SHAP, Fairlearn (day 60)
for d in 30 90 120; do                          # early-warning curve
  python src/spark_etl.py --stage features --cutoff $d
  python src/train.py --cutoff $d --quick
done
(cd src && python scalability.py)              # pandas vs Spark local[1|2|4], 25-200% of the click log
echo "Done. Start the dashboard with: streamlit run app/streamlit_app.py"
