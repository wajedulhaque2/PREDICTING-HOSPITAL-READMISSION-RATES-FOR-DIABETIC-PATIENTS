# Predicting Hospital Readmission for Diabetic Patients

A machine-learning notebook for predicting hospital readmission outcomes from structured diabetic-patient encounter data. The project treats readmission as a **three-class classification problem**: `<30`, `>30`, and `NO`.

**Python · pandas · scikit-learn · imbalanced-learn · XGBoost · model selection · classification**

## Project objective

The goal is to build and compare classification approaches for hospital readmission while dealing with a difficult class-imbalance problem. Rather than relying on accuracy alone, the notebook also evaluates **macro-F1** and class-level precision/recall so performance on the minority readmission classes is visible.

## Data

The notebook expects two local CSV files:

```text
diabetic_data_training.csv
diabetic_data_test.csv
```

The target column is:

```text
readmitted
```

The dataset shown in the notebook contains **50 columns** before separating the target. Features include demographic variables, admission/discharge information, time in hospital, laboratory/procedure counts, medication indicators, diagnoses and diabetes-treatment fields.

The raw data files are not included in this repository, so the notebook cannot be rerun without supplying files with the same schema.

## Workflow

### 1. Data preparation

The notebook separates the `readmitted` target from the predictor columns and identifies numeric and categorical variables for preprocessing.

The final numeric set shown in the notebook includes variables such as:

- `time_in_hospital`
- `num_lab_procedures`
- `num_procedures`
- `num_medications`
- `number_outpatient`
- `number_emergency`
- `number_inpatient`
- `number_diagnoses`

Categorical variables include demographics, diagnosis fields, medication states, admission/discharge IDs and other encounter attributes.

### 2. Reusable preprocessing pipeline

The project uses scikit-learn / imbalanced-learn pipelines so preprocessing and modelling are applied consistently. The notebook imports and uses tools including:

- missing-value imputation;
- one-hot encoding for categorical features;
- standardisation for numeric features;
- feature selection;
- SMOTE, Tomek Links and SMOTE-Tomek approaches for class imbalance;
- grid/randomised hyperparameter search.

### 3. Exploratory unsupervised analysis

The notebook includes **PCA + K-means clustering** as an exploratory step before the supervised model comparisons.

### 4. Supervised models

The notebook experiments with several classifiers and model structures:

- Multi-Layer Perceptron (MLP);
- Logistic Regression;
- Random Forest;
- Support Vector Machine (SVM);
- Voting Classifier;
- two-stage classification variants;
- threshold adjustment for the `<30` class.

## Selected results recorded in the notebook

The saved notebook outputs show the following test results for several evaluated variants:

| Model / variant | Test accuracy | Macro-F1 |
|---|---:|---:|
| Logistic Regression | 0.5867 | 0.4176 |
| MLP — Grid Search CV | 0.5865 | 0.4323 |
| MLP — Randomized Search CV | 0.5860 | 0.3972 |
| Two-stage Logistic Regression | 0.5115 | 0.4239 |
| Two-stage MLP | 0.5153 | 0.3805 |
| Logistic Regression with `<30` threshold tuning | 0.5565 | **0.4526** |

The threshold-tuned logistic-regression experiment illustrates the central modelling trade-off in the notebook: sacrificing some overall accuracy can improve macro-F1 and minority-class performance.

## Why macro-F1 matters here

The three readmission outcomes are not equally represented. A model can therefore obtain reasonable overall accuracy while still performing poorly on the less frequent readmission classes. The notebook explicitly explores resampling and decision-threshold changes to make that trade-off visible.

## Repository structure

```text
.
├── Notebook.ipynb   # complete analysis, preprocessing, modelling and saved outputs
└── README.md
```

## How to run

1. Clone or download the repository.
2. Place `diabetic_data_training.csv` and `diabetic_data_test.csv` beside `Notebook.ipynb`.
3. Install the Python packages used in the notebook, including pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, SciPy, matplotlib and seaborn.
4. Open `Notebook.ipynb` in Jupyter Notebook, JupyterLab or VS Code.
5. Run the cells from top to bottom.

## Limitations

- The training and test CSV files are not stored in the repository.
- The saved notebook contains experiments with different model structures, resampling methods and thresholds rather than a packaged production inference service.
- Performance should be interpreted across the per-class metrics and macro-F1, not from accuracy alone.
- The notebook demonstrates predictive modelling on the supplied dataset; it should not be interpreted as a clinical decision system.

## Skills demonstrated

**Data preprocessing · mixed numeric/categorical pipelines · imbalanced classification · SMOTE/Tomek sampling · PCA · K-means · Logistic Regression · MLP · Random Forest · SVM · ensemble modelling · hyperparameter tuning · threshold optimisation · classification evaluation**
