"""
Script to save preprocessing artifacts (scaler and feature columns) from the trained models.
Run this after training models in the notebook to save the necessary preprocessing information.
"""
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# This script should be run after the models are trained in the notebook
# It assumes the variables X_train_final, scaler, etc. are available

def save_preprocessing_artifacts(X_train_final, scaler):
    """
    Save the scaler and feature column order for use in the Streamlit app.
    
    Parameters:
    -----------
    X_train_final : pd.DataFrame
        Final preprocessed training data
    scaler : StandardScaler
        Fitted scaler used for training
    """
    # Save the scaler
    joblib.dump(scaler, 'scaler.pkl')
    print("✓ Scaler saved as scaler.pkl")
    
    # Save the feature column order
    feature_columns = list(X_train_final.columns)
    joblib.dump(feature_columns, 'feature_columns.pkl')
    print("✓ Feature columns saved as feature_columns.pkl")
    print(f"  Total features: {len(feature_columns)}")
    
    return True

if __name__ == "__main__":
    print("This script should be run from within the notebook after training.")
    print("Make sure X_train_final and scaler variables are available.")
    print("\nExample usage in notebook:")
    print("  from save_preprocessing_artifacts import save_preprocessing_artifacts")
    print("  save_preprocessing_artifacts(X_train_final, scaler)")

