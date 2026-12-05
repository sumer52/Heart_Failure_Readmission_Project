# Heart Failure 30-Day Readmission Prediction — Final Report

## Executive Summary
Logistic Regression was selected. Test accuracy 89.50%, precision 85.24%, recall 78.61%, F1 81.79%, ROC-AUC 0.956. It had negligible generalization gaps. This is not a claim of clinical readiness.

## Final comparison table
| Model | Train Acc. | Test Acc. | Precision | Recall | F1 | ROC-AUC | Fit Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 89.44% | 89.50% | 85.24% | 78.61% | 81.79% | 0.956 | Reasonable generalization |
| KNN | 85.92% | 85.00% | 87.19% | 58.61% | 70.10% | 0.925 | Reasonable generalization |
| Decision Tree | 87.19% | 84.33% | 77.65% | 67.08% | 71.98% | 0.898 | Evidence of overfitting |

## Deliverable notes
- Full narrative, Q1–Q14, visualizations, leakage audit, imbalance extension, configurations and checklist are in `Final_Report.html` and `Final_Report.pdf`.
- Complete numeric evidence and experiment tables are in `outputs/`.
- The executable analysis is `heart_failure_project.py`; the notebook is `Heart_Failure_Readmission_Project.ipynb`.
