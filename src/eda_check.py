import pandas as pd

def perform_eda():
    train = pd.read_csv('data/TRAIN.csv')
    
    print("--- DATA INTEGRITY REPORT ---")
    missing = train.isnull().sum().sum()
    print(f"Total Missing Values: {missing}")
    
    balance = train['Class'].value_counts(normalize=True) * 100
    print("\n--- CLASS DISTRIBUTION ---")
    print(f"Normal (Class 0): {balance[0]:.2f}%")
    print(f"Faulty (Class 1): {balance[1]:.2f}%")
    
    print("\n--- FEATURE SCALES (First 5) ---")
    print(train[['F01', 'F02', 'F03', 'F04', 'F05']].describe().loc[['min', 'max']])

if __name__ == "__main__":
    perform_eda()