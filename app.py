import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
from preprocessing import preprocess_input_data

# Page configuration
st.set_page_config(
    page_title="Chronic Kidney Disease Prediction",
    page_icon="🫘",
    layout="wide"
)

# Title and description
st.title("🫘 Chronic Kidney Disease Prediction")
st.markdown("""
This application predicts whether a patient has chronic kidney disease (CKD) based on clinical and laboratory features.
Please fill in the patient information below to get a prediction.
""")

# Check if models exist
@st.cache_resource
def load_models():
    """Load the trained models"""
    models = {}
    model_files = {
        'SVM': 'svm_model.pkl',
        'Random Forest': 'random_forest_model.pkl',
        'KNN': 'knn_model.pkl'
    }
    
    for name, file in model_files.items():
        if os.path.exists(file):
            try:
                models[name] = joblib.load(file)
            except Exception as e:
                st.error(f"Error loading {name} model: {e}")
        else:
            st.warning(f"Model file {file} not found. Please train the models first using the notebook.")
    
    return models

# Load models
models = load_models()

if not models:
    st.error("No models found. Please run the notebook to train and save the models first.")
    st.stop()

# Define feature information
numerical_features = ['age', 'bp', 'sod', 'pot', 'hemo', 'pcv', 'rbcc']
skewed_features = ['bgr', 'bu', 'sc', 'wbcc']
categorical_features = {
    'sg': ['1.005', '1.010', '1.015', '1.020', '1.025'],
    'al': ['0.0', '1.0', '2.0', '3.0', '4.0', '5.0'],
    'su': ['0.0', '1.0', '2.0', '3.0', '4.0', '5.0'],
    'rbc': ['normal', 'abnormal'],
    'pc': ['normal', 'abnormal'],
    'pcc': ['notpresent', 'present'],
    'ba': ['notpresent', 'present'],
    'htn': ['no', 'yes'],
    'dm': ['no', 'yes'],
    'cad': ['no', 'yes'],
    'appet': ['good', 'poor'],
    'pe': ['no', 'yes'],
    'ane': ['no', 'yes']
}

# Create input form
st.header("Patient Information")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Demographics & Vital Signs")
    age = st.number_input("Age (years)", min_value=0, max_value=120, value=50, step=1)
    bp = st.number_input("Blood Pressure (mm/Hg)", min_value=0, max_value=300, value=80, step=1)
    
    st.subheader("Urine Analysis")
    sg = st.selectbox("Specific Gravity", categorical_features['sg'], index=3)
    al = st.selectbox("Albumin", categorical_features['al'], index=0)
    su = st.selectbox("Sugar", categorical_features['su'], index=0)
    rbc = st.selectbox("Red Blood Cells", categorical_features['rbc'], index=0)
    pc = st.selectbox("Pus Cell", categorical_features['pc'], index=0)
    pcc = st.selectbox("Pus Cell Clumps", categorical_features['pcc'], index=0)
    ba = st.selectbox("Bacteria", categorical_features['ba'], index=0)

with col2:
    st.subheader("Blood Tests")
    bgr = st.number_input("Blood Glucose Random (mg/dl)", min_value=0, max_value=1000, value=121, step=1)
    bu = st.number_input("Blood Urea (mg/dl)", min_value=0, max_value=500, value=42, step=1)
    sc = st.number_input("Serum Creatinine (mg/dl)", min_value=0.0, max_value=100.0, value=1.3, step=0.1, format="%.1f")
    sod = st.number_input("Sodium (mEq/L)", min_value=0, max_value=200, value=138, step=1)
    pot = st.number_input("Potassium (mEq/L)", min_value=0.0, max_value=50.0, value=4.4, step=0.1, format="%.1f")
    hemo = st.number_input("Hemoglobin (g/dl)", min_value=0.0, max_value=20.0, value=12.6, step=0.1, format="%.1f")
    pcv = st.number_input("Packed Cell Volume (%)", min_value=0, max_value=100, value=40, step=1)
    wbcc = st.number_input("White Blood Cell Count (cells/cumm)", min_value=0, max_value=50000, value=8000, step=100)
    rbcc = st.number_input("Red Blood Cell Count (millions/cumm)", min_value=0.0, max_value=10.0, value=4.8, step=0.1, format="%.1f")

st.subheader("Medical History & Symptoms")
col3, col4 = st.columns(2)

with col3:
    htn = st.selectbox("Hypertension", categorical_features['htn'], index=0)
    dm = st.selectbox("Diabetes Mellitus", categorical_features['dm'], index=0)
    cad = st.selectbox("Coronary Artery Disease", categorical_features['cad'], index=0)

with col4:
    appet = st.selectbox("Appetite", categorical_features['appet'], index=0)
    pe = st.selectbox("Pedal Edema", categorical_features['pe'], index=0)
    ane = st.selectbox("Anemia", categorical_features['ane'], index=0)

# Prediction button
if st.button("🔍 Predict", type="primary", use_container_width=True):
    # Create input data dictionary with scalar values
    input_data = {
        'age': age,
        'bp': bp,
        'sg': float(sg),
        'al': float(al),
        'su': float(su),
        'rbc': rbc,
        'pc': pc,
        'pcc': pcc,
        'ba': ba,
        'bgr': bgr,
        'bu': bu,
        'sc': sc,
        'sod': sod,
        'pot': pot,
        'hemo': hemo,
        'pcv': pcv,
        'wbcc': wbcc,
        'rbcc': rbcc,
        'htn': htn,
        'dm': dm,
        'cad': cad,
        'appet': appet,
        'pe': pe,
        'ane': ane
    }
    
    try:
        # Preprocess the input data
        # Try to load scaler and feature columns if they exist
        scaler = None
        feature_columns = None
        
        if os.path.exists('scaler.pkl'):
            try:
                scaler = joblib.load('scaler.pkl')
            except:
                pass
        
        if os.path.exists('feature_columns.pkl'):
            try:
                feature_columns = joblib.load('feature_columns.pkl')
            except:
                pass
        
        # Preprocess input data
        df_input_processed = preprocess_input_data(input_data, scaler=scaler, feature_columns=feature_columns)
        
        # Get predictions from all models
        predictions = {}
        probabilities = {}
        
        for model_name, model in models.items():
            try:
                # Try to get feature names from the model if it's a tree-based model
                if hasattr(model, 'feature_names_in_'):
                    expected_features = model.feature_names_in_
                    # Align columns
                    for feat in expected_features:
                        if feat not in df_input_processed.columns:
                            df_input_processed[feat] = 0
                    df_input_processed = df_input_processed[expected_features]
                
                pred = model.predict(df_input_processed)
                proba = model.predict_proba(df_input_processed)
                
                predictions[model_name] = pred[0]
                probabilities[model_name] = proba[0]
            except Exception as e:
                st.error(f"Error making prediction with {model_name}: {e}")
                with st.expander(f"Debug info for {model_name}"):
                    st.write(f"Input shape: {df_input_processed.shape}")
                    st.write(f"Input columns ({len(df_input_processed.columns)}): {list(df_input_processed.columns)[:20]}...")
                    if hasattr(model, 'feature_names_in_'):
                        st.write(f"Model expects ({len(model.feature_names_in_)}): {list(model.feature_names_in_)[:20]}...")
        
        # Display results
        st.header("📊 Prediction Results")
        
        if predictions:
            # Create results dataframe
            results_data = []
            for model_name in predictions.keys():
                pred_class = "CKD" if predictions[model_name] == 0 else "Not CKD"
                ckd_prob = probabilities[model_name][0] * 100
                notckd_prob = probabilities[model_name][1] * 100
                
                results_data.append({
                    'Model': model_name,
                    'Prediction': pred_class,
                    'CKD Probability (%)': f"{ckd_prob:.2f}",
                    'Not CKD Probability (%)': f"{notckd_prob:.2f}"
                })
            
            results_df = pd.DataFrame(results_data)
            st.dataframe(results_df, use_container_width=True, hide_index=True)
            
            # Consensus prediction
            ckd_votes = sum(1 for p in predictions.values() if p == 0)
            notckd_votes = sum(1 for p in predictions.values() if p == 1)
            
            st.subheader("🎯 Consensus Prediction")
            if ckd_votes > notckd_votes:
                st.error(f"**Prediction: Chronic Kidney Disease (CKD)**")
                st.info(f"Vote: {ckd_votes} models predict CKD, {notckd_votes} models predict Not CKD")
            elif notckd_votes > ckd_votes:
                st.success(f"**Prediction: No Chronic Kidney Disease (Not CKD)**")
                st.info(f"Vote: {notckd_votes} models predict Not CKD, {ckd_votes} models predict CKD")
            else:
                st.warning("**Prediction: Inconclusive**")
                st.info("Models are split in their predictions. Please consult with a healthcare professional.")
            
            # Average probabilities
            avg_ckd_prob = np.mean([prob[0] for prob in probabilities.values()]) * 100
            avg_notckd_prob = np.mean([prob[1] for prob in probabilities.values()]) * 100
            
            st.subheader("📈 Average Probabilities")
            col_prob1, col_prob2 = st.columns(2)
            with col_prob1:
                st.metric("CKD Probability", f"{avg_ckd_prob:.2f}%")
            with col_prob2:
                st.metric("Not CKD Probability", f"{avg_notckd_prob:.2f}%")
            
            # Disclaimer
            st.markdown("---")
            st.warning("⚠️ **Disclaimer**: This prediction is for educational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for medical decisions.")
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.exception(e)

# Sidebar with information
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This application uses machine learning models trained on the UCI Chronic Kidney Disease dataset to predict whether a patient has CKD.
    
    **Models Used:**
    - Support Vector Machine (SVM)
    - Random Forest
    - K-Nearest Neighbors (KNN)
    
    **Features:**
    - Demographics and vital signs
    - Urine analysis results
    - Blood test results
    - Medical history and symptoms
    """)
    
    st.markdown("---")
    st.markdown("**Note**: Make sure the model files (`.pkl`) are in the same directory as this app.")

