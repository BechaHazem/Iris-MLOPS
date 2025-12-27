"""
Script to load the Iris dataset from scikit-learn and save it as CSV.
"""
import pandas as pd
from sklearn.datasets import load_iris

def main():
    # Load the Iris dataset
    iris = load_iris()
    
    # Create a DataFrame with feature columns
    df = pd.DataFrame(
        data=iris.data,
        columns=iris.feature_names
    )
    
    # Add the target column
    df['target'] = iris.target
    
    # Save to CSV
    df.to_csv('data/iris.csv', index=False)
    print(f"Iris dataset saved to data/iris.csv")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())

if __name__ == "__main__":
    main()
