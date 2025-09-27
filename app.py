from flask import Flask, request, render_template, redirect, url_for
import pandas as pd
import os
from predictor import load_models, make_prediction

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = 'uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

uploaded_data = None  # Cache uploaded CSV for later use

with app.app_context():
    load_models()

@app.route('/', methods=['GET', 'POST'])
def index():
    global uploaded_data
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)

        if file and file.filename.endswith('.csv'):
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            uploaded_data = pd.read_csv(filepath)  # Store CSV for later detail view
            predictions_df = make_prediction(uploaded_data)

            if predictions_df is not None:
                results = predictions_df.to_dict(orient='records')
                summary = {
                    'total_companies': len(results),
                    'red_count': predictions_df[predictions_df['Risk_Level'] == 'Red'].shape[0],
                    'orange_count': predictions_df[predictions_df['Risk_Level'] == 'Orange'].shape[0],
                    'yellow_count': predictions_df[predictions_df['Risk_Level'] == 'Yellow'].shape[0],
                }
                return render_template('results.html', results=results, summary=summary)
            else:
                error_message = "Could not generate predictions. Please ensure the CSV format is correct."
                return render_template('index.html', error=error_message)

    return render_template('index.html')

@app.route('/company/<company_id>')
def company_details(company_id):
    """Show detailed line graph for a single company."""
    global uploaded_data
    if uploaded_data is None:
        return redirect(url_for('index'))
    
    # Convert both sides to string for comparison
    company_df = uploaded_data[uploaded_data['Company_ID'].astype(str) == str(company_id)].sort_values('Month')
    
    if company_df.empty:
        return f"No data available for company: {company_id}", 404

    chart_data = {
        'month': company_df['Month'].tolist(),
        'electricity': company_df['Monthly_Electricity_kWh'].tolist(),
        'gst': company_df['Monthly_GST_Filing_Amount'].tolist(),
        'sentiment': company_df['Sentiment_Score'].tolist(),
        'supply_risk': company_df['Supply_Chain_Risk'].tolist(),
    }
    return render_template('company_detail.html', company_id=company_id, chart_data=chart_data)

