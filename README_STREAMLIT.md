# Chronic Kidney Disease Prediction - Streamlit App

This Streamlit application provides an interactive interface for predicting chronic kidney disease (CKD) using machine learning models.

## Setup Instructions

### 1. Install Dependencies

Make sure you have all required packages installed:

```bash
pip install -r requirements.txt
```

Or if using a virtual environment:

```bash
# Activate virtual environment
.\venv\Scripts\Activate.ps1  # Windows PowerShell
# or
.\venv\Scripts\activate.bat  # Windows CMD

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Models (if not already done)

Run the Jupyter notebook `Kidney_Chronic_Disease.ipynb` to train the models. The notebook will save three model files:
- `svm_model.pkl`
- `random_forest_model.pkl`
- `knn_model.pkl`

### 3. Save Preprocessing Artifacts (Recommended)

After training the models in the notebook, run this code in a notebook cell to save the preprocessing artifacts:

```python
from save_preprocessing_artifacts import save_preprocessing_artifacts

# Make sure X_train_final and scaler are available from the notebook
save_preprocessing_artifacts(X_train_final, scaler)
```

This will create:
- `scaler.pkl` - The fitted StandardScaler
- `feature_columns.pkl` - The feature column order

**Note**: The app will work without these files, but having them ensures more accurate predictions.

### 4. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

## Using the App

1. **Fill in Patient Information**: 
   - Enter demographic information (age, blood pressure)
   - Provide urine analysis results
   - Enter blood test values
   - Select medical history and symptoms

2. **Click "Predict"**: 
   - The app will preprocess your input and run it through all three models
   - Results will show predictions from each model
   - A consensus prediction will be displayed
   - Average probabilities for CKD and Not CKD will be shown

3. **Interpret Results**:
   - The consensus prediction is based on majority vote from all three models
   - Probabilities indicate the confidence level of each prediction
   - **Important**: This is for educational purposes only and should not replace professional medical advice

## File Structure

```
Kidney Chronic Disease/
├── app.py                          # Main Streamlit application
├── preprocessing.py                 # Preprocessing functions
├── save_preprocessing_artifacts.py # Helper to save scaler and features
├── requirements.txt                # Python dependencies
├── Kidney_Chronic_Disease.ipynb    # Training notebook
├── svm_model.pkl                   # Trained SVM model
├── random_forest_model.pkl         # Trained Random Forest model
├── knn_model.pkl                   # Trained KNN model
├── scaler.pkl                      # (Optional) Saved scaler
└── feature_columns.pkl             # (Optional) Saved feature columns
```

## Features

- **Interactive Input Forms**: Easy-to-use forms for entering patient data
- **Multiple Model Predictions**: Uses SVM, Random Forest, and KNN models
- **Consensus Prediction**: Combines predictions from all models
- **Probability Scores**: Shows confidence levels for predictions
- **Responsive Design**: Works on different screen sizes

## Troubleshooting

### Models Not Found
- Make sure you've run the notebook and trained the models
- Check that `.pkl` files are in the same directory as `app.py`

### Column Mismatch Errors
- Run the `save_preprocessing_artifacts` function in the notebook after training
- This ensures the app uses the correct feature order

### Import Errors
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Check that you're using the correct Python environment

## Disclaimer

⚠️ **This application is for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for medical decisions.**

