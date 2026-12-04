# Heart Failure 30-Day Readmission Prediction

End-to-end machine learning pipeline evaluating Logistic Regression, K-Nearest Neighbors (KNN), and Decision Tree classifiers for predicting 30-day hospital readmission (`Readmitted_30_Days`) across 12,000 heart failure patient records.

## Outcome
The complete pipeline was run on the supplied 12,000-record CSV (`dataset_12000_records.csv`). Logistic Regression was selected for this project: test accuracy **89.50%**, precision **85.24%**, recall **78.61%**, F1 **81.79%**, and ROC-AUC **0.956**, with negligible train–test gaps. This is not a claim of clinical readiness.

## Project Structure
```text
Heart_Failure_Readmission_Project/
├── heart_failure_project.py                     # Reproducible ML training, CV tuning & evaluation script
├── Heart_Failure_Readmission_Project_Source.ipynb # Clean source notebook
├── Heart_Failure_Readmission_Project.ipynb      # Executed notebook with all cell outputs
├── dataset_12000_records.csv                    # 12,000-record patient dataset (36 columns)
├── Final_Model_Comparison.csv                   # Final model comparison summary table
├── Final_Report.md                              # Markdown summary report
├── Final_Report.html                            # Self-contained HTML report with embedded charts
├── Final_Report.pdf                             # Printable 14-page PDF report
├── Month_1_Heart_Failure_Readmission_Project.pdf # Original project specification PDF
├── figures/                                     # Interactive HTML charts and confusion-matrix tables
├── outputs/                                     # Metrics, CV experiment tables, evidence JSON & QA logs
├── requirements.txt                             # Python package dependencies
├── .env.example                                 # Optional environment variable template
└── .gitignore                                   # Git ignore rules
```

## Exact Final Configurations
- **Logistic Regression**: `solver='liblinear'`, L2 regularization, `C=10`, `max_iter=2000`, `random_state=42`.
- **KNN**: `n_neighbors=21`, uniform weights, Euclidean/Minkowski `p=2`, scaled numerical features.
- **Decision Tree**: `max_depth=7`, `min_samples_leaf=20`, `min_samples_split=2`, `random_state=42`.

## Important Findings
- **Target split**: 8,400 class 0 (70%) and 3,600 class 1 (30%).
- **Data quality**: No missing cells, duplicate rows, duplicate IDs, constant/near-constant, or highly sparse columns were found.
- **Model comparison**: Logistic Regression led all five required test metrics and had 154 false negatives.
- **KNN**: High precision (87.19%) but lower recall (58.61%) and 298 false negatives.
- **Decision Tree**: Showed overfitting evidence, especially a 5.08 percentage-point F1 gap.
- **Class imbalance extension**: Class-weighted Logistic Regression (`class_weight='balanced'`) raised recall from 78.61% to 87.22% while reducing precision from 85.24% to 76.49%.

## Main Limitations
Unknown representativeness; no temporal/external validation; uncertain timing of some discharge variables; no calibration or clinical threshold optimization; no subgroup fairness audit; and possible omitted clinical/social variables.

## Setup & Installation

### Prerequisites
- Python 3.10+ (tested on Python 3.13)

### Install Dependencies
```bash
python -m venv .venv
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Optional Environment Variables
`heart_failure_project.py` supports optional overrides via environment variables (see `.env.example`):
- `HF_DATA_PATH`: Path to the input CSV (default: `dataset_12000_records.csv`)
- `HF_OUTPUT_DIR`: Directory for generated outputs (default: `outputs`)

## Execution
Run the full ML pipeline script:
```bash
python heart_failure_project.py
```

Execute the Jupyter notebook end-to-end:
```bash
jupyter nbconvert --to notebook --execute Heart_Failure_Readmission_Project_Source.ipynb --output Heart_Failure_Readmission_Project.ipynb --ExecutePreprocessor.timeout=900
```

## HTML Report Note
`Final_Report.html` is self-contained and can be opened directly in any browser; all six interactive charts are embedded inside the file.
