import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Load the Titanic dataset
titanic = sns.load_dataset("titanic")

# Set the plot style
sns.set(style="whitegrid")

# ------------------------------
# 1. Histogram: Age Distribution
# ------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(titanic['age'].dropna(), bins=20, kde=True, color='skyblue')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()

# ------------------------------
# 2. Bar Chart: Gender Distribution
# ------------------------------
plt.figure(figsize=(6, 4))
sns.countplot(data=titanic, x='sex', palette='pastel')
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.show()

# ------------------------------
# 3. Survival Rate by Gender
# ------------------------------
plt.figure(figsize=(6, 4))
sns.barplot(data=titanic, x='sex', y='survived', palette='Set2')
plt.title('Survival Rate by Gender')
plt.ylabel('Survival Rate')
plt.xlabel('Gender')
plt.ylim(0, 1)
plt.show()

# ------------------------------
# 4. Survival Rate by Gender & Class
# ------------------------------
plt.figure(figsize=(8, 5))
sns.barplot(data=titanic, x='sex', y='survived', hue='pclass', palette='Set3')
plt.title('Survival Rate by Gender and Passenger Class')
plt.ylabel('Survival Rate')
plt.xlabel('Gender')
plt.ylim(0, 1)
plt.legend(title='Class')
plt.show()

# ------------------------------
# 5. Survival Rate by Age Group
# ------------------------------
# Bin ages into categories
titanic['age_group'] = pd.cut(
    titanic['age'], 
    bins=[0, 12, 18, 35, 50, 65, 100], 
    labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior', 'Elder']
)

plt.figure(figsize=(10, 5))
sns.barplot(data=titanic, x='age_group', y='survived', palette='coolwarm')
plt.title('Survival Rate by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Survival Rate')
plt.ylim(0, 1)
plt.show()