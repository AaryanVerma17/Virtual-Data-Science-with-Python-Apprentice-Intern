import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 150

df = pd.read_csv('../data/titanic_raw.csv')

# ---------- WEEK 1: CLEANING ----------
print("=== BEFORE CLEANING ===")
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

df_clean = df.copy()

# Drop 'deck' - 77% missing, not useful
df_clean = df_clean.drop(columns=['deck'])

# Fill age with median grouped by pclass+sex (more accurate than global median)
df_clean['age'] = df_clean.groupby(['pclass','sex'])['age'].transform(lambda x: x.fillna(x.median()))

# Fill embarked/embark_town with mode
df_clean['embarked'] = df_clean['embarked'].fillna(df_clean['embarked'].mode()[0])
df_clean['embark_town'] = df_clean['embark_town'].fillna(df_clean['embark_town'].mode()[0])

# Correct dtypes
df_clean['survived'] = df_clean['survived'].astype(int)
df_clean['pclass'] = df_clean['pclass'].astype(int)
df_clean['sex'] = df_clean['sex'].astype('category')
df_clean['embarked'] = df_clean['embarked'].astype('category')

# Note on duplicates: this dataset has no passenger ID/name column, so identical
# rows across all 14 remaining features are common by coincidence (e.g. two 3rd-class
# men aged 22 who both paid the same fare and embarked at the same port) rather than
# true duplicate records. Dropping them would silently delete real, distinct passengers,
# so we deliberately keep all rows and only flag the count for transparency.
dup_count = df_clean.duplicated().sum()
print(f"Rows with identical feature values (kept — not true duplicates, dataset lacks passenger IDs): {dup_count}")

# Feature engineering used across the project
df_clean['family_size'] = df_clean['sibsp'] + df_clean['parch'] + 1
df_clean['is_alone'] = (df_clean['family_size'] == 1).astype(int)

print("\n=== AFTER CLEANING ===")
print(df_clean.isnull().sum())
print(df_clean.dtypes)

df_clean.to_csv('../data/titanic_clean.csv', index=False)

# ---------- WEEK 1 VISUALIZATIONS (3 required) ----------

# 1. Missing values heatmap (raw data, before cleaning)
plt.figure(figsize=(9,5))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
plt.title('Missing Values Map — Raw Titanic Dataset')
plt.xlabel('Column')
plt.tight_layout()
plt.savefig('charts/w1_missing_values.png')
plt.close()

# 2. Age distribution histogram (after cleaning)
plt.figure(figsize=(8,5))
sns.histplot(df_clean['age'], bins=30, kde=True, color='steelblue')
plt.title('Age Distribution of Passengers (Post-Cleaning)')
plt.xlabel('Age (years)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('charts/w1_age_hist.png')
plt.close()

# 3. Correlation heatmap
plt.figure(figsize=(8,6))
num_cols = ['survived','pclass','age','sibsp','parch','fare','family_size','is_alone']
corr = df_clean[num_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Matrix — Numeric Features')
plt.tight_layout()
plt.savefig('charts/w1_correlation.png')
plt.close()

print("\nWeek 1 charts saved.")
