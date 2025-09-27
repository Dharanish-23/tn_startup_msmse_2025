import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import xgboost as xgb
import shap
import warnings
import os

warnings.filterwarnings("ignore", category=UserWarning, module='xgboost')

# Global variables to hold loaded models and explainer
lstm_model, xgb_model, meta_model, data_transformer, shap_explainer, tab_feature_names = (None,) * 6

def load_models():
    """Loads all models, transformer, and creates the SHAP explainer."""
    global lstm_model, xgb_model, meta_model, data_transformer, shap_explainer, tab_feature_names
    
    print("🚀 Loading models and transformer...")
    model_path = 'models'
    lstm_model = load_model(os.path.join(model_path, "lstm_model.keras"))
    xgb_model = joblib.load(os.path.join(model_path, "xgb_model.joblib"))
    meta_model = joblib.load(os.path.join(model_path, "meta_model.joblib"))
    data_transformer = joblib.load(os.path.join(model_path, "data_transformer.joblib"))
    
    # Create the SHAP explainer for the XGBoost model
    shap_explainer = shap.TreeExplainer(xgb_model)
    
    # Store the feature names for SHAP explanations
    cat_features = data_transformer.named_transformers_['one_hot'].get_feature_names_out()
    rem_features = [f for f in data_transformer.feature_names_in_ if f not in ['Sector', 'Location']]
    tab_feature_names = list(cat_features) + rem_features
    # We need to reorder them to match the tabular data creation
    time_series_cols = ['Monthly_Electricity_kWh', 'Monthly_GST_Filing_Amount', 'Sentiment_Score', 'Supply_Chain_Risk']
    # Filter out columns that are not used in the final tabular feature set for the model
    final_tab_cols = [c for c in tab_feature_names if c not in ['Company_ID', 'Month'] + time_series_cols]
    tab_feature_names = final_tab_cols

    print("✅ Models, transformer, and SHAP explainer loaded successfully.")

def get_risk_level(probability):
    """Categorizes risk based on probability score."""
    prob = probability * 100
    if prob > 75:
        return 'Red'
    elif prob > 50:
        return 'Orange'
    elif prob > 25:
        return 'Yellow'
    else:
        return 'Green'

def make_prediction(input_df):
    """Takes a DataFrame and returns prediction results with explanations."""
    if data_transformer is None:
        load_models()

    print("🔍 Processing input data...")
    test_df = input_df.copy()
    test_df['Month'] = pd.to_datetime(test_df['Month'], format='%Y-%m', errors='coerce')
    test_df = test_df.sort_values(['Company_ID', 'Month']).dropna(subset=['Month'])

    # Transform data
    X_new_transformed = data_transformer.transform(test_df)
    X_new_transformed_df = pd.DataFrame(X_new_transformed, columns=data_transformer.get_feature_names_out())
    for col in [c for c in X_new_transformed_df.columns if c not in ['remainder__Company_ID', 'remainder__Month']]:
        X_new_transformed_df[col] = pd.to_numeric(X_new_transformed_df[col], errors='coerce').fillna(0)

    # Create sequences
    X_time_new, X_tab_new, identifiers = [], [], []
    for company_id in X_new_transformed_df['remainder__Company_ID'].unique():
        company_df = X_new_transformed_df[X_new_transformed_df['remainder__Company_ID'] == company_id]
        if len(company_df) >= 12:
            for i in range(len(company_df) - 12 + 1):
                ts_cols = ['remainder__Monthly_Electricity_kWh', 'remainder__Monthly_GST_Filing_Amount', 'remainder__Sentiment_Score', 'remainder__Supply_Chain_Risk']
                X_time_new.append(company_df[ts_cols].iloc[i:i+12].values)
                tab_cols = [c for c in company_df.columns if c not in ts_cols + ['remainder__Company_ID', 'remainder__Month']]
                X_tab_new.append(company_df[tab_cols].iloc[i+12-1].values)
                last_month = company_df['remainder__Month'].iloc[i+12-1]
                identifiers.append({'Company_ID': company_id, 'Prediction_Month': pd.to_datetime(last_month, unit='D').strftime('%Y-%m')})
    
    if not identifiers:
        return None

    X_time_new = np.array(X_time_new, dtype=np.float32)
    X_tab_new = np.array(X_tab_new, dtype=np.float32)

    # --- ENHANCEMENT: Generate SHAP explanations ---
    print("🧠 Generating predictions and explanations...")
    shap_values = shap_explainer.shap_values(X_tab_new)
    
    # Get top 3 reasons for each prediction
    top_reasons = []
    for i in range(len(shap_values)):
        # Associate shap values with feature names
        feature_impacts = {name: val for name, val in zip(tab_feature_names, shap_values[i])}
        # Get top 3 features that push the prediction higher (towards distress)
        top_positive_features = sorted(feature_impacts.items(), key=lambda item: item[1], reverse=True)[:3]
        top_reasons.append(", ".join([f[0].replace('remainder__', '') for f in top_positive_features]))

    # --- Make Predictions ---
    p_l_new = lstm_model.predict(X_time_new, verbose=0).ravel()
    p_x_new = xgb_model.predict(xgb.DMatrix(X_tab_new))
    meta_new = np.vstack([p_l_new, p_x_new]).T
    final_probabilities = meta_model.predict_proba(meta_new)[:, 1]
    
    results_df = pd.DataFrame(identifiers)
    results_df['Distress_Probability'] = final_probabilities
    results_df['Risk_Level'] = results_df['Distress_Probability'].apply(get_risk_level)
    results_df['Top_Risk_Factors'] = top_reasons
    
    latest_predictions = results_df.loc[results_df.groupby('Company_ID')['Prediction_Month'].idxmax()]
    latest_predictions['Distress_Probability'] = (latest_predictions['Distress_Probability'] * 100).round(1)
    
    return latest_predictions.sort_values(by='Distress_Probability', ascending=False)