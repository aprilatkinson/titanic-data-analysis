"""
Titanic Data Analysis and JSON Export
Author: April Atkinson
Description: Analyze Titanic passenger data, engineer features, and export to JSON
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
from pathlib import Path

# Set up paths
DATA_DIR = Path("data")
CSV_FILE = DATA_DIR / "titanic.csv"
JSON_FILE = DATA_DIR / "titanic_data.json"

# Create data directory if it doesn't exist
DATA_DIR.mkdir(exist_ok=True)

print("Project setup complete!")
print(f"Data directory: {DATA_DIR}")
print(f"CSV file location: {CSV_FILE}")

# Load dataset
df = pd.read_csv(CSV_FILE)

print(f"\nDataset loaded successfully! Shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst few rows:")
print(df.head())

print("\n" + "=" * 50)
print("DESCRIPTIVE STATISTICS (NUMERIC COLUMNS)")
print("=" * 50)

# Select numeric columns
numeric_df = df.select_dtypes(include=[np.number])

# Calculate statistics
stats = {}

for col in numeric_df.columns:
    stats[col] = {
        'mean': numeric_df[col].mean(),
        'median': numeric_df[col].median(),
        'std': numeric_df[col].std()
    }

# Display results
for col, values in stats.items():
    print(f"\n{col}:")
    print(f"  Mean:   {values['mean']:.2f}")
    print(f"  Median: {values['median']:.2f}")
    print(f"  Std:    {values['std']:.2f}")

print("\n" + "=" * 50)
print("MISSING VALUES ANALYSIS")
print("=" * 50)

missing_data = {}

for col in df.columns:
    missing_count = df[col].isna().sum()
    missing_percent = (missing_count / len(df)) * 100

    missing_data[col] = {
        'missing_count': missing_count,
        'missing_percent': missing_percent
    }

    print(
        f"{col:12} | "
        f"Missing: {missing_count:3d} "
        f"({missing_percent:5.2f}%)"
    )

print("\n" + "=" * 50)
print("FEATURE ENGINEERING")
print("=" * 50)

# Create a copy of the dataframe
df_features = df.copy()

# Feature 1: Family Size
df_features['FamilySize'] = df_features['SibSp'] + df_features['Parch'] + 1

print("\nFamilySize feature preview:")
print(df_features[['SibSp', 'Parch', 'FamilySize']].head(10))

# Feature 2: Is Alone
df_features['IsAlone'] = (df_features['FamilySize'] == 1).astype(int)

print("\nIsAlone feature preview:")
print(df_features[['FamilySize', 'IsAlone']].head(10))

# Feature 3: Age Group
def categorize_age(age):
    if pd.isna(age):
        return "Unknown"
    elif age < 18:
        return "Child"
    elif age < 30:
        return "YoungAdult"
    elif age < 50:
        return "Adult"
    else:
        return "Senior"

df_features['AgeGroup'] = df_features['Age'].apply(categorize_age)

print("\nAgeGroup feature preview:")
print(df_features[['Age', 'AgeGroup']].head(10))

print("\n" + "=" * 50)
print("FEATURE ANALYSIS: SURVIVED vs NOT SURVIVED")
print("=" * 50)

# Compare FamilySize between survivors and non-survivors
family_survival = df_features.groupby('Survived')['FamilySize'].agg(['mean', 'median', 'std'])

print("\nFamilySize by Survival:")
print(family_survival)

# Compare IsAlone between survivors and non-survivors
alone_survival = df_features.groupby('Survived')['IsAlone'].mean()

print("\nIsAlone by Survival (proportion):")
print(alone_survival)

# Compare AgeGroup distribution by survival
print("\nAgeGroup by Survival (counts):")

agegroup_survival = (
    df_features
    .groupby(['Survived', 'AgeGroup'])
    .size()
    .unstack(fill_value=0)
)

print(agegroup_survival)

print("\nAgeGroup by Survival (proportions):")
agegroup_props = agegroup_survival.div(agegroup_survival.sum(axis=1), axis=0)
print(agegroup_props)

# ==================================================
# JSON EXPORT CLASSES
# ==================================================

class Passenger:
    """
    Represents a Titanic passenger for JSON export.
    """
    def __init__(
        self,
        passenger_id,
        name,
        sex,
        age,
        survived,
        pclass,
        fare,
        embarked,
        family_size,
        is_alone,
        age_group
    ):
        self.passenger_id = int(passenger_id)
        self.name = str(name)
        self.sex = str(sex)
        self.age = float(age) if pd.notna(age) else None
        self.survived = int(survived)
        self.pclass = int(pclass)
        self.fare = float(fare)
        self.embarked = str(embarked) if pd.notna(embarked) else None
        self.family_size = int(family_size)
        self.is_alone = int(is_alone)
        self.age_group = str(age_group)

    def to_dict(self):
        """Convert passenger to dictionary for JSON serialization."""
        return {
            "passenger_id": self.passenger_id,
            "name": self.name,
            "sex": self.sex,
            "age": self.age,
            "survived": self.survived,
            "pclass": self.pclass,
            "fare": self.fare,
            "embarked": self.embarked,
            "family_size": self.family_size,
            "is_alone": self.is_alone,
            "age_group": self.age_group,
        }
class TitanicDataset:
    """
    Represents the entire Titanic dataset with methods for JSON export.
    """
    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.passengers = []
        self._create_passengers()

    def _create_passengers(self):
        """Create Passenger objects from dataframe rows."""
        for _, row in self.dataframe.iterrows():
            p = Passenger(
                passenger_id=row.get("PassengerId"),
                name=row.get("Name"),
                sex=row.get("Sex"),
                age=row.get("Age"),
                survived=row.get("Survived"),
                pclass=row.get("Pclass"),
                fare=row.get("Fare"),
                embarked=row.get("Embarked"),
                family_size=row.get("FamilySize"),
                is_alone=row.get("IsAlone"),
                age_group=row.get("AgeGroup"),
            )
            self.passengers.append(p)

    def get_summary_stats(self):
        """Return simple summary statistics for validation/output."""
        total = len(self.passengers)
        survived = sum(1 for p in self.passengers if p.survived == 1)
        not_survived = total - survived

        ages = [p.age for p in self.passengers if p.age is not None]
        fares = [p.fare for p in self.passengers if p.fare is not None]

        avg_age = sum(ages) / len(ages) if ages else None
        avg_fare = sum(fares) / len(fares) if fares else None

        return {
            "total_passengers": total,
            "survived": survived,
            "did_not_survive": not_survived,
            "survival_rate": float(self.dataframe["Survived"].mean()),
            "average_age": float(avg_age) if avg_age is not None else None,
            "average_fare": float(avg_fare) if avg_fare is not None else None,
        }

    def to_json(self, filename=JSON_FILE):
        """Export dataset to a JSON file (pretty printed)."""
        data = {
            "metadata": {
                "dataset_name": "Titanic Passenger Dataset",
                "export_date": datetime.now().isoformat(),
                "rows": int(self.dataframe.shape[0]),
                "columns": list(self.dataframe.columns),
                "summary": self.get_summary_stats(),
            },
            "passengers": [p.to_dict() for p in self.passengers],
        }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"\n✅ Data exported to: {filename}")
        return data

# Build dataset object from engineered dataframe and export to JSON
dataset = TitanicDataset(df_features)
dataset.to_json()

# Validate JSON output
print("\n" + "=" * 50)
print("JSON VALIDATION")
print("=" * 50)

with open(JSON_FILE, "r", encoding="utf-8") as f:
    json_data = json.load(f)

print("Top-level keys:", list(json_data.keys()))
print("Metadata keys:", list(json_data["metadata"].keys()))
print("Number of passengers in JSON:", len(json_data["passengers"]))

# Quick spot-check of first passenger record
print("\nFirst passenger record keys:", list(json_data["passengers"][0].keys()))
print("First passenger record:", json_data["passengers"][0])

# ==================================================
# LAB SUBMISSION EXPLANATION (NOT EXECUTED)
# ==================================================
# Engineered features:
# - FamilySize (SibSp + Parch + 1)
# - IsAlone (1 if FamilySize == 1 else 0)
# - AgeGroup (Child / YoungAdult / Adult / Senior / Unknown)
#
# These features differentiated survival outcomes:
# Survivors had a higher median FamilySize (2 vs 1),
# traveling alone was far more common among non-survivors (~68%)
# than survivors (~48%), and children showed higher survival rates
# than adults and seniors.
#
# Using classes (Passenger, TitanicDataset) helped encapsulate
# data processing and ensured the exported JSON was structured,
# validated, and reusable.
