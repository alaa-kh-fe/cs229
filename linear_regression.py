import pandas as pd
from sklearn.datasets import fetch_california_housing

def explore_data():
    # Load the dataset directly into a Pandas DataFrame
    # as_frame=True returns a 'Bunch' object where 'frame' is the full DataFrame
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    print("--- First 5 Rows ---")
    print(df.head())

    print("\n--- Dataset Info (Columns, Types, Missing Values) ---")
    print(df.info())

    print("\n--- Summary Statistics ---")
    # We transpose (.T) for better readability of many features
    print(df.describe().T)

    print("\n--- Target Variable Distribution (MedHouseVal) ---")
    print(df['MedHouseVal'].describe())

    # Quick check for correlations with the target
    print("\n--- Correlation with Median House Value ---")
    print(df.corr()['MedHouseVal'].sort_values(ascending=False))

if __name__ == "__main__":
    explore_data()