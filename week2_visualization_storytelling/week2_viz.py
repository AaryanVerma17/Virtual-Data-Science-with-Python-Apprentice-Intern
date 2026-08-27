import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 150
df = pd.read_csv('../data/titanic_clean.csv')

# 1. Survival rate by class and sex (grouped bar)
plt.figure(figsize=(8,5))
g = df.groupby(['class','sex'])['survived'].mean().reset_index()
sns.barplot(data=g, x='class', y='survived', hue='sex', palette=['#e07a5f','#3d5a80'])
plt.title('Survival Rate by Class and Sex')
plt.ylabel('Survival Rate')
plt.xlabel('Passenger Class')
plt.ylim(0,1)
plt.tight_layout()
plt.savefig('charts/w2_survival_class_sex.png')
plt.close()

# 2. Age distribution split by survival (KDE overlay)
plt.figure(figsize=(8,5))
sns.kdeplot(data=df[df.survived==1], x='age', fill=True, label='Survived', color='#2a9d8f', alpha=0.5)
sns.kdeplot(data=df[df.survived==0], x='age', fill=True, label='Did not survive', color='#e76f51', alpha=0.5)
plt.title('Age Distribution: Survivors vs Non-Survivors')
plt.xlabel('Age'); plt.legend()
plt.tight_layout()
plt.savefig('charts/w2_age_survival_kde.png')
plt.close()

# 3. Fare vs survival (box plot, log scale)
plt.figure(figsize=(8,5))
sns.boxplot(data=df, x='survived', y='fare', palette=['#e76f51','#2a9d8f'])
plt.yscale('log')
plt.xticks([0,1], ['Did not survive','Survived'])
plt.title('Fare Paid vs Survival Outcome (log scale)')
plt.ylabel('Fare (log scale)'); plt.xlabel('')
plt.tight_layout()
plt.savefig('charts/w2_fare_survival_box.png')
plt.close()

# 4. Family size vs survival rate (line/point)
plt.figure(figsize=(8,5))
fam = df.groupby('family_size')['survived'].agg(['mean','count']).reset_index()
fam = fam[fam['count']>=5]
sns.pointplot(data=fam, x='family_size', y='mean', color='#3d5a80')
plt.title('Survival Rate by Family Size (groups with n≥5)')
plt.xlabel('Family Size (incl. self)'); plt.ylabel('Survival Rate')
plt.tight_layout()
plt.savefig('charts/w2_family_survival.png')
plt.close()

# 5. Embarkation port vs survival, stacked/grouped
plt.figure(figsize=(8,5))
ct = pd.crosstab(df['embark_town'], df['survived'], normalize='index')
ct.columns = ['Did not survive','Survived']
ct.plot(kind='bar', stacked=True, color=['#e76f51','#2a9d8f'], figsize=(8,5))
plt.title('Survival Outcome by Embarkation Port')
plt.ylabel('Proportion'); plt.xlabel('Port of Embarkation')
plt.xticks(rotation=0)
plt.legend(title='')
plt.tight_layout()
plt.savefig('charts/w2_embark_survival.png')
plt.close()

print("Week 2 charts saved.")
