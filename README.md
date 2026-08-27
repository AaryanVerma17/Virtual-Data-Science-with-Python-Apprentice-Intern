# Titanic Passenger Survival — Data Science Internship Project

**Program:** Yuva Intern — Virtual Data Science with Python Apprentice Internship
**Author:** Aaryan Verma

## Overview

A single five-week project analyzing the Titanic passenger dataset end-to-end: data
acquisition and cleaning, exploratory analysis, visual storytelling, statistical
hypothesis testing, and predictive modeling. Each week builds directly on the
previous week's output — there is one dataset and one narrative running through
the whole repo, not five disconnected exercises.

## Structure

```
data/                              raw and cleaned dataset (shared across all weeks)
week1_data_cleaning_eda/           acquisition, cleaning, and EDA (3 charts)
week2_visualization_storytelling/  5 narrative visualizations
week3_hypothesis_testing/          4 statistical hypothesis tests
week4_ml_model/                    logistic regression + decision tree classifiers
requirements.txt                   Python dependencies
```

The Week 5 deliverable is a synthesis report (see the submitted Word document) that
draws on the outputs of Weeks 1–4 rather than introducing new code.

## How to reproduce

```bash
pip install -r requirements.txt
cd week1_data_cleaning_eda
python acquire_data.py      # downloads titanic_raw.csv into ../data/
python clean_and_eda.py     # produces titanic_clean.csv + charts/
cd ../week2_visualization_storytelling && python week2_viz.py
cd ../week3_hypothesis_testing && python week3_stats.py
cd ../week4_ml_model && python week4_ml.py
```

## Weekly summary

| Week | Focus | Key result |
|---|---|---|
| 1 | Cleaning & EDA | Resolved missingness in `age`, `deck`, `embarked`; engineered `family_size`, `is_alone` |
| 2 | Visualization & storytelling | 5 charts showing survival split by class, sex, age, fare, family size, port |
| 3 | Hypothesis testing | Sex, class, and fare significantly associated with survival (p < 0.001); age not significant in isolation (p = 0.082) |
| 4 | ML model | Logistic regression: 80.4% accuracy, ROC-AUC 0.849 on held-out test data |
| 5 | Final report | Synthesis of all four weeks + strategic recommendations |

## Dataset

Titanic passenger dataset (891 records), loaded via `seaborn.load_dataset('titanic')`.
