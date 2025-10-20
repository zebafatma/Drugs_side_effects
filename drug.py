# ===============================
# Import Required Libraries
# ===============================
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from collections import Counter
import re

# ===============================
# Load Dataset
# ===============================
data = pd.read_csv('drugs.csv')
print(f'The dataset has {data.shape[0]} rows and {data.shape[1]} columns')
print("Columns:", data.columns)
print(data.info())
print(data.head())

# ===============================
# Data Cleaning & Preprocessing
# ===============================
data.drop(columns=['brand_names'], inplace=True)

# Check duplicates
duplicate_rows = data[data.duplicated()]
print("Duplicate Rows Count:", duplicate_rows.shape[0])

# Convert and clean rating/activity columns
data['activity'] = data['activity'].astype(str).str.replace(r'\s+', '', regex=True).str.rstrip('%').astype('float') / 100

# Handle missing values
data['alcohol'] = data['alcohol'].fillna('0').replace({'X': 1})
data['side_effects'] = data['side_effects'].fillna('Unknown')
data['related_drugs'] = data['related_drugs'].fillna('Unknown')
data['generic_name'] = data['generic_name'].replace(np.nan, 'Unknown')
data['drug_classes'] = data['drug_classes'].replace(np.nan, 'Unknown')
data['rx_otc'] = data['rx_otc'].replace(np.nan, 'Unknown')
data['pregnancy_category'] = data['pregnancy_category'].replace(np.nan, 'Unknown')

# Ensure numeric columns are properly converted
data['rating'] = pd.to_numeric(data['rating'], errors='coerce').fillna(0)
data['no_of_reviews'] = pd.to_numeric(data['no_of_reviews'], errors='coerce').fillna(0)
data['alcohol'] = data['alcohol'].apply(lambda x: 1 if str(x).strip().lower() in ['yes', 'y', '1', 'true', 'x'] else 0)

print("Missing values summary:\n", data.isna().sum())

# Save cleaned version
data_version2 = data.copy()
data_version2.to_csv('drugs_version2.csv', index=False)

# ===============================
# Encode Categorical Variables
# ===============================
data_ver3 = pd.read_csv('drugs_version2.csv')
label_encoder = LabelEncoder()
for col in ['csa', 'rx_otc', 'generic_name', 'medical_condition', 'pregnancy_category', 'side_effects']:
    data_ver3[col] = label_encoder.fit_transform(data_ver3[col])

df = pd.DataFrame(
    data_ver3,
    columns=['generic_name', 'medical_condition', 'no_of_reviews', 'side_effects',
             'rating', 'csa', 'pregnancy_category', 'rx_otc', 'alcohol']
)
print(df.head(10))

# ===============================
# Standardization
# ===============================
scaler = StandardScaler()
df_std = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)
print(df_std.head())

# ===============================
# Correlation Heatmap
# ===============================
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

# ===============================
# Exploratory Visualizations
# ===============================
# Rating distribution
plt.figure(figsize=(10, 6))
sns.countplot(x="rating", data=data, palette="viridis", legend=False)
plt.title("Distribution of Ratings")
plt.show()

# Top 10 drugs by rating
drug_ratings = data.groupby('generic_name')['rating'].mean().sort_values(ascending=False).head(10)
plt.figure(figsize=(10, 6))
sns.barplot(x=drug_ratings.values, y=drug_ratings.index, palette="magma", legend=False)
plt.title("Top 10 Drugs by Average Rating")
plt.xlabel("Average Rating")
plt.ylabel("Drug")
plt.show()

# Most common side effects
side_effects = data['side_effects'].value_counts().head(10)
plt.figure(figsize=(10, 6))
sns.barplot(x=side_effects.values, y=side_effects.index, palette="coolwarm", legend=False)
plt.title("Most Common Side Effects")
plt.show()

# Alcohol warning distribution
plt.figure(figsize=(10, 6))
sns.countplot(x="alcohol", data=data, palette="Set2", legend=False)
plt.title("Alcohol Warning Distribution")
plt.show()

# Most commonly reviewed drugs
top_drugs = data['generic_name'].value_counts().head(10)
plt.figure(figsize=(10, 6))
sns.barplot(x=top_drugs.values, y=top_drugs.index, palette="viridis", legend=False)
plt.title("Most Commonly Reviewed Drugs")
plt.show()

# ===============================
# Frequency Analysis
# ===============================
data_ver4 = pd.read_csv('drugs_version2.csv')

# Medical conditions
medical_condition_counts = data_ver4['medical_condition'].value_counts().sort_values(ascending=False)
print("\nMedical Condition Frequency:\n", medical_condition_counts)
medical_condition_counts.to_csv('medical_condition_counts.csv')

# Side effects
def extract_side_effects(text): return [effect.strip() for effect in re.split(r'[;]', text)]
side_effects = data_ver4['side_effects'].dropna().apply(extract_side_effects).explode()
side_effect_counts = side_effects.value_counts().sort_values(ascending=False)
print("\nSide Effect Frequency:\n", side_effect_counts)
side_effect_counts.to_csv('side_effect_counts.csv')

# Drug classes
def extract_drug_classes(text): return [effect.strip() for effect in re.split(r'[,]', text)]
drug_classes = data_ver4['drug_classes'].dropna().apply(extract_drug_classes).explode()
drug_classes_counts = drug_classes.value_counts().sort_values(ascending=False)
print("\nDrug Class Frequency:\n", drug_classes_counts)
drug_classes_counts.to_csv('drug_classes_counts.csv')

# ===============================
# Feature Engineering (Symptoms & Conditions)
# ===============================
data_ver4['Hives'] = data_ver4['side_effects'].apply(lambda x: 'hives' in x.lower())
data_ver4['Difficult Breathing'] = data_ver4['side_effects'].apply(lambda x: 'difficult breathing' in x.lower() or 'difficulty breathing' in x.lower())
data_ver4['Itching'] = data_ver4['side_effects'].apply(lambda x: 'itching' in x.lower())
data_ver4['Upper respiratory combinations'] = data_ver4['drug_classes'].apply(lambda x: 'Upper respiratory combinations' in x)
data_ver4['Topical steroids'] = data_ver4['drug_classes'].apply(lambda x: 'Topical steroids' in x)
data_ver4['Topical acne agents'] = data_ver4['drug_classes'].apply(lambda x: 'Topical acne agents' in x)
data_ver4['Pain'] = data_ver4['medical_condition'].apply(lambda x: 'Pain' in x)
data_ver4['Colds & Flu'] = data_ver4['medical_condition'].apply(lambda x: 'Colds & Flu' in x)
data_ver4['Acne'] = data_ver4['medical_condition'].apply(lambda x: 'Acne' in x)

# ===============================
# Barplots for Engineered Features
# ===============================
sns.set_theme(style="whitegrid")
features = [
    ("Hives", "Count of Hives"),
    ("Difficult Breathing", "Count of Difficult Breathing"),
    ("Itching", "Count of Itching"),
    ("Upper respiratory combinations", "Count of Upper Respiratory Combinations"),
    ("Topical steroids", "Count of Topical Steroids"),
    ("Topical acne agents", "Count of Topical Acne Agents"),
    ("Pain", "Count of Pain Condition"),
    ("Colds & Flu", "Count of Colds & Flu Condition"),
    ("Acne", "Count of Acne Condition")
]
colors = ["#4c72b0", "#dd8452"]

for feature, title in features:
    plt.figure(figsize=(6, 4))
    counts = data_ver4[feature].value_counts().reindex([0, 1], fill_value=0)
    ax = sns.barplot(x=counts.index, y=counts.values, palette=colors)
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha='center', va='bottom', fontsize=10, fontweight="bold")
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel(feature)
    plt.ylabel("Count")
    plt.xticks([0, 1], ['False', 'True'])
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    sns.despine(left=True, bottom=True)
    plt.show()

# ===============================
# Dashboard-style Grid Plot for Engineered Features
# ===============================
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.flatten()

for i, (feature, title) in enumerate(features):
    counts = data_ver4[feature].value_counts().reindex([0, 1], fill_value=0)
    sns.barplot(x=counts.index, y=counts.values, palette=colors, ax=axes[i])
    axes[i].set_title(title, fontsize=12, fontweight="bold")
    axes[i].set_ylabel("Count", fontsize=10)
    axes[i].set_xticks([0, 1])
    axes[i].set_xticklabels(["False", "True"], fontsize=10, fontweight="bold")
    axes[i].grid(axis='y', linestyle="--", alpha=0.7)
    for p in axes[i].patches:
        axes[i].annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width()/2., p.get_height()), 
                         ha="center", va="bottom", fontsize=9, fontweight="bold")

for j in range(i+1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.suptitle("Engineered Feature Distributions", fontsize=16, fontweight="bold", y=1.02)
plt.show()
