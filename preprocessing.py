"""
Preprocessing functions for the Chronic Kidney Disease prediction app.
This module contains functions to preprocess input data to match the training pipeline.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def preprocess_input_data(input_data, scaler=None, feature_columns=None):
    """
    Preprocess input data to match the training pipeline.
    
    Parameters:
    -----------
    input_data : dict or pd.DataFrame
        Input data with all features
    scaler : StandardScaler, optional
        Fitted scaler from training. If None, scaling will be skipped.
    feature_columns : list, optional
        Expected column order after preprocessing. If None, will be inferred.
    
    Returns:
    --------
    processed_data : pd.DataFrame
        Preprocessed data ready for prediction
    """
    # Convert to DataFrame if dict
    if isinstance(input_data, dict):
        # Ensure all values are scalars, not lists
        clean_data = {}
        for key, value in input_data.items():
            # If value is a list, take the first element
            if isinstance(value, (list, tuple)) and len(value) > 0:
                clean_data[key] = value[0]
            else:
                clean_data[key] = value
        df = pd.DataFrame([clean_data])
    else:
        df = input_data.copy()
        # If DataFrame columns contain lists, extract first element
        for col in df.columns:
            if df[col].dtype == 'object':
                # Check if first value is a list
                first_val = df[col].iloc[0] if len(df) > 0 else None
                if isinstance(first_val, (list, tuple)):
                    df[col] = df[col].apply(lambda x: x[0] if isinstance(x, (list, tuple)) and len(x) > 0 else x)
    
    # Define feature lists
    numerical_features = ['age', 'bp', 'sod', 'pot', 'hemo', 'pcv', 'rbcc']
    skewed_features = ['bgr', 'bu', 'sc', 'wbcc']
    categorical_features = ['sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
    
    # Step 1: Apply log transformation to skewed features
    for col in skewed_features:
        if col in df.columns:
            # Ensure column is numeric and contains scalar values
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[f'log_{col}'] = np.log1p(df[col])
            df = df.drop(columns=[col])
    
    # Step 2: Convert categorical features to appropriate types
    # sg, al, su are numeric but categorical
    for col in ['sg', 'al', 'su']:
        if col in df.columns:
            df[col] = df[col].astype(str)
    
    # Step 3: One-hot encode categorical features
    df_encoded = pd.get_dummies(df, columns=categorical_features, drop_first=False)
    
    # Step 4: Align columns with expected feature order if provided
    if feature_columns is not None:
        # Add missing columns with 0
        for col in feature_columns:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        
        # Remove extra columns
        df_encoded = df_encoded[feature_columns]
    
    # Step 5: Scale numerical features if scaler is provided
    if scaler is not None:
        numerical_cols_to_scale = numerical_features + [f'log_{col}' for col in skewed_features]
        # Only scale columns that exist
        numerical_cols_present = [col for col in numerical_cols_to_scale if col in df_encoded.columns]
        
        if numerical_cols_present:
            df_encoded[numerical_cols_present] = scaler.transform(df_encoded[numerical_cols_present])
    
    return df_encoded

