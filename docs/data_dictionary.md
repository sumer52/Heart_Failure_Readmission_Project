# Data Dictionary and Provenance

## Dataset

- File: `dataset_12000_records.csv`
- Observed size: 12,000 rows and 36 columns.
- Target: `Readmitted_30_Days`; the project specification defines 1 as readmitted within 30 days and 0 otherwise.
- Data provenance, collection site/time, sampling frame, license, feature units, and field-level definitions were not included with the supplied archive.
- The observed values and names below document this file only; they do not establish clinical meaning or validity.

## Fields

| Field | Observed role/type | Missing | Observed levels | Description / caveat |
|---|---|---:|---|---|
| `Patient_ID` | identifier (`str`) | 0.0% | — | Record identifier; exclude from model predictors. |
| `Age` | numeric (`int64`) | 0.0% | — | Definition inferred from the field name only; source definition and availability time have not been verified. |
| `Gender` | categorical (`str`) | 0.0% | Female, Male | Definition inferred from the field name only; source definition and availability time have not been verified. |
| `BMI` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Smoking_Status` | categorical (`str`) | 0.0% | No, Yes | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Alcohol_Consumption` | categorical (`str`) | 0.0% | No, Yes | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Exercise_Frequency` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Hypertension` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Diabetes` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Chronic_Kidney_Disease` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Coronary_Artery_Disease` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Previous_Stroke` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Atrial_Fibrillation` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Previous_HF_Admissions` | numeric (`int64`) | 0.0% | — | Definition inferred from the field name only; source definition and availability time have not been verified. |
| `Previous_Hospital_Admissions` | numeric (`int64`) | 0.0% | — | Definition inferred from the field name only; source definition and availability time have not been verified. |
| `Heart_Failure_Type` | categorical (`str`) | 0.0% | HFmrEF, HFpEF, HFrEF | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `NYHA_Class` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Ejection_Fraction` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Systolic_BP` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Diastolic_BP` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Heart_Rate` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Oxygen_Saturation` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Creatinine` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Sodium` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Potassium` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Hemoglobin` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Blood_Glucose` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `BNP` | numeric (`float64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Length_of_Stay` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `ICU_Admission` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Emergency_Admission` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Beta_Blocker` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `ACE_ARB` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Diuretic` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `SGLT2_Inhibitor` | numeric (`int64`) | 0.0% | — | Definition, units, coding provenance, and time of measurement are not supplied; interpretation from the name alone is provisional. |
| `Readmitted_30_Days` | target (`int64`) | 0.0% | 0, 1 | Binary outcome label; 1 indicates 30-day readmission and 0 indicates no 30-day readmission (per project specification). |

## Leakage and eligibility

See `reports/data_quality/feature_eligibility.csv`. `Patient_ID` and the target
are excluded. The four provisional candidates are based only on demographic
or explicitly prior-history names and still require source verification.
Admission-course, medication, laboratory, vital, and severity features are
excluded from the conservative candidate set until their availability at a
defined prediction time is documented. No temporal availability claim can be
verified from the CSV.

## Known limitations

- No source provenance, dates, encounter identifiers, or external cohort.
- All 12,000 patient identifiers are unique in this file; repeated encounters
  cannot be detected using an encounter key that is not present.
- No missing values are observed in this reference file; pipeline imputation
  remains necessary for new data and must be fit only on training folds.
- This file is for educational/research use; no clinical interpretation,
  threshold, or decision rule has been validated.
