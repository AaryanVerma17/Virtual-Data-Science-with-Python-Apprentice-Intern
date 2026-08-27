import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 150
df = pd.read_csv('../data/titanic_clean.csv')

results = {}

# Hypothesis 1: Sex and survival are independent (Chi-square test of independence)
ct1 = pd.crosstab(df['sex'], df['survived'])
chi2, p1, dof, exp = stats.chi2_contingency(ct1)
results['h1_sex_survival'] = dict(chi2=chi2, p=p1, dof=dof, table=ct1)

# Hypothesis 2: Mean age of survivors == mean age of non-survivors (independent t-test)
age_surv = df[df.survived==1]['age']
age_died = df[df.survived==0]['age']
t2, p2 = stats.ttest_ind(age_surv, age_died, equal_var=False)
results['h2_age_ttest'] = dict(t=t2, p=p2, mean_surv=age_surv.mean(), mean_died=age_died.mean())

# Hypothesis 3: Survival rate differs across passenger class (Chi-square)
ct3 = pd.crosstab(df['pclass'], df['survived'])
chi2_3, p3, dof3, exp3 = stats.chi2_contingency(ct3)
results['h3_class_survival'] = dict(chi2=chi2_3, p=p3, dof=dof3, table=ct3)

# Hypothesis 4: Fare differs by survival (Mann-Whitney U, since fare is heavily skewed)
u4, p4 = stats.mannwhitneyu(df[df.survived==1]['fare'], df[df.survived==0]['fare'], alternative='two-sided')
results['h4_fare_mannwhitney'] = dict(u=u4, p=p4,
                                       median_surv=df[df.survived==1]['fare'].median(),
                                       median_died=df[df.survived==0]['fare'].median())

for k,v in results.items():
    print(k, {kk:vv for kk,vv in v.items() if kk not in ('table',)})

# Visualizations supporting the tests
# Chart A: sex vs survival counts (with chi2 annotation context)
plt.figure(figsize=(7,5))
sns.countplot(data=df, x='sex', hue='survived', palette=['#e76f51','#2a9d8f'])
plt.title(f"Survival Counts by Sex (Chi-sq={chi2:.1f}, p={p1:.2e})")
plt.legend(title='Survived', labels=['No','Yes'])
plt.tight_layout()
plt.savefig('charts/w3_sex_survival_chi2.png')
plt.close()

# Chart B: age boxplot survivors vs not (t-test context)
plt.figure(figsize=(7,5))
sns.boxplot(data=df, x='survived', y='age')
plt.xticks([0,1], ['Did not survive','Survived'])
plt.title(f"Age by Survival (t={t2:.2f}, p={p2:.3f})")
plt.xlabel(''); plt.tight_layout()
plt.savefig('charts/w3_age_ttest.png')
plt.close()

# Chart C: class vs survival rate (chi2 context)
plt.figure(figsize=(7,5))
rate = df.groupby('pclass')['survived'].mean().reset_index()
sns.barplot(data=rate, x='pclass', y='survived', color='#3d5a80')
plt.title(f"Survival Rate by Class (Chi-sq={chi2_3:.1f}, p={p3:.2e})")
plt.ylabel('Survival Rate'); plt.xlabel('Passenger Class')
plt.tight_layout()
plt.savefig('charts/w3_class_chi2.png')
plt.close()

import json
summary = {
    'h1_sex_survival': {'chi2': float(chi2), 'p': float(p1)},
    'h2_age_ttest': {'t': float(t2), 'p': float(p2), 'mean_surv': float(age_surv.mean()), 'mean_died': float(age_died.mean())},
    'h3_class_survival': {'chi2': float(chi2_3), 'p': float(p3)},
    'h4_fare_mannwhitney': {'u': float(u4), 'p': float(p4), 'median_surv': float(df[df.survived==1]['fare'].median()), 'median_died': float(df[df.survived==0]['fare'].median())}
}
with open('week3_results.json','w') as f:
    json.dump(summary, f, indent=2)
print("\nWeek 3 charts + results saved.")
