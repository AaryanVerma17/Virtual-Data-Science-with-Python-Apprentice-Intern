"""Week 1 - Step 1: Data Acquisition
Downloads the Titanic passenger dataset via seaborn's built-in loader
and saves it as ../data/titanic_raw.csv.
"""
import seaborn as sns

df = sns.load_dataset('titanic')
df.to_csv('../data/titanic_raw.csv', index=False)
print(f"Saved {df.shape[0]} rows, {df.shape[1]} columns to ../data/titanic_raw.csv")
