import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

def train_model():
    print("Loading Data...")
    train_df = pd.read_csv('data/TRAIN.csv')
    test_df = pd.read_csv('data/TEST.csv')

    X = train_df.drop(columns=['Class'])
    y = train_df['Class']
    X_test_final = test_df.drop(columns=['ID'])
    test_ids = test_df['ID']

    print("Building Pipeline...")
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', HistGradientBoostingClassifier(
            max_iter=300, 
            learning_rate=0.05, 
            max_depth=7, 
            random_state=42
        ))
    ])

    print("Performing 5-Fold Cross-Validation...")
    cv_scores = cross_val_score(pipeline, X, y, cv=5)
    print(f"Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print("\n")
    print("--- Final Training on Full Dataset ---")
    pipeline.fit(X, y)

    print("Generating Predictions...")
    final_preds = pipeline.predict(X_test_final)

    submission = pd.DataFrame({
        'ID': test_ids,
        'CLASS': final_preds
    })

    submission.to_csv('submission/FINAL.csv', index=False)
    print("Done! FINAL.csv saved in 'submission/' folder")

if __name__ == "__main__":
    train_model()