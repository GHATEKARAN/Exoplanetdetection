import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from flask import Flask, render_template, request, jsonify, send_file
import os
import random
import json
from dotenv import load_dotenv
import google.generativeai as genai
from datetime import datetime
from io import BytesIO
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
from reportlab.lib import colors
import warnings
import logging

# Suppress warnings and logs
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GLOG_minloglevel'] = '2'
logging.getLogger('absl').setLevel(logging.ERROR)

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Configure Gemini
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
gemini_model = genai.GenerativeModel('gemini-2.5-pro')

# Load and preprocess data, train model once at startup
def load_and_train_model():
    # Load the data
    df = pd.read_csv("kepler_minimal_cleaned.csv", skipinitialspace=True)
    
    # Handle missing values
    df = df.dropna()
    
    # Filter for confirmed (1) and false (0) for training and sample data
    df_binary = df[df['koi_disposition'] != -1].copy()
    df_binary['koi_disposition'] = df_binary['koi_disposition'].astype(int)
    
    # Features and target
    X = df_binary[['koi_period', 'koi_duration', 'koi_depth', 'koi_prad', 'koi_teq', 'koi_model_snr']]
    y = df_binary['koi_disposition']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    class_report = classification_report(y_test, y_pred, output_dict=True)
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()
    
    # ROC curve data
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    roc_data = {
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'auc': float(roc_auc)
    }
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).to_dict('records')
    
    # Feature distributions for visualization
    feature_distributions = {}
    for col in X.columns:
        feature_distributions[col] = {
            'exoplanet': df_binary[df_binary['koi_disposition'] == 1][col].describe().to_dict(),
            'not_exoplanet': df_binary[df_binary['koi_disposition'] == 0][col].describe().to_dict(),
            'histogram_exoplanet': np.histogram(df_binary[df_binary['koi_disposition'] == 1][col], bins=30)[0].tolist(),
            'histogram_not_exoplanet': np.histogram(df_binary[df_binary['koi_disposition'] == 0][col], bins=30)[0].tolist(),
            'bins': np.histogram(df_binary[df_binary['koi_disposition'] == 1][col], bins=30)[1].tolist()
        }
    
    # Class distribution
    class_counts = df_binary['koi_disposition'].value_counts().to_dict()
    class_distribution = {
        'labels': ['Exoplanet', 'Not Exoplanet'],
        'counts': [class_counts.get(1, 0), class_counts.get(0, 0)]
    }
    
    # Store sample data for random selection
    sample_data = df_binary[['koi_period', 'koi_duration', 'koi_depth', 'koi_prad', 'koi_teq', 'koi_model_snr']].to_dict('records')
    
    return model, scaler, class_report, conf_matrix, feature_importance, sample_data, roc_data, feature_distributions, class_distribution

# Initialize model, scaler, and sample data
model, scaler, class_report, conf_matrix, feature_importance, sample_data, roc_data, feature_distributions, class_distribution = load_and_train_model()

def generate_scientific_report(features, prediction, confidence, feature_names):
    """Generate a comprehensive scientific report using Gemini AI"""
    
    # Prepare the prompt for Gemini
    prompt = f"""
    You are an expert astrophysicist and data scientist specializing in exoplanet detection and characterization. 
    Generate a comprehensive scientific report for the following exoplanet candidate prediction.

    PREDICTION DETAILS:
    - Classification: {prediction}
    - Confidence: {confidence:.2%}
    
    OBSERVATIONAL PARAMETERS:
    - Orbital Period (koi_period): {features[0]:.4f} days
    - Transit Duration (koi_duration): {features[1]:.4f} hours
    - Transit Depth (koi_depth): {features[2]:.4f} ppm
    - Planetary Radius (koi_prad): {features[3]:.4f} Earth radii
    - Equilibrium Temperature (koi_teq): {features[4]:.2f} K
    - Signal-to-Noise Ratio (koi_model_snr): {features[5]:.2f}

    Please provide a detailed scientific report with the following sections:

    1. EXECUTIVE SUMMARY
    - Brief overview of the prediction and key findings
    
    2. OBSERVATIONAL DATA ANALYSIS
    - Detailed analysis of each parameter
    - What each parameter tells us about the candidate
    - Comparison with known exoplanets
    
    3. PHYSICAL CHARACTERISTICS
    - Planet type classification (Hot Jupiter, Super-Earth, etc.)
    - Estimated mass and composition
    - Habitability considerations
    - Host star characteristics inferred from the data
    
    4. DETECTION METHODOLOGY
    - Transit method explanation
    - Signal strength assessment
    - Confidence level interpretation
    
    5. SCIENTIFIC SIGNIFICANCE
    - Uniqueness of this candidate
    - Research value
    - Follow-up observation recommendations
    
    6. POTENTIAL SOURCES OF ERROR
    - False positive scenarios
    - Data quality considerations
    - Systematic uncertainties
    
    7. CONCLUSIONS AND RECOMMENDATIONS
    - Summary of findings
    - Suggested next steps for verification
    - Future research directions

    Format the report professionally with clear section headers and scientific rigor.
    """
    
    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error generating report: {str(e)}"

def create_pdf_report(report_text, features, prediction, confidence, feature_names):
    """Create a PDF report from the generated text"""
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.75*inch, bottomMargin=0.75*inch)
    
    # Container for the 'Flowable' objects
    elements = []
    
    # Define styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1a237e'),
        spaceAfter=30,
        alignment=1  # Center
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#283593'),
        spaceAfter=12,
        spaceBefore=12
    )
    
    # Title
    elements.append(Paragraph("EXOPLANET CANDIDATE ANALYSIS REPORT", title_style))
    elements.append(Spacer(1, 0.2*inch))
    
    # Metadata
    elements.append(Paragraph(f"<b>Report Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    elements.append(Paragraph(f"<b>Classification:</b> {prediction}", styles['Normal']))
    elements.append(Paragraph(f"<b>Confidence Level:</b> {confidence:.2%}", styles['Normal']))
    elements.append(Spacer(1, 0.3*inch))
    
    # Parameters Table
    elements.append(Paragraph("OBSERVATIONAL PARAMETERS", heading_style))
    
    param_data = [
        ['Parameter', 'Value', 'Unit'],
        ['Orbital Period', f'{features[0]:.4f}', 'days'],
        ['Transit Duration', f'{features[1]:.4f}', 'hours'],
        ['Transit Depth', f'{features[2]:.4f}', 'ppm'],
        ['Planetary Radius', f'{features[3]:.4f}', 'Earth radii'],
        ['Equilibrium Temperature', f'{features[4]:.2f}', 'Kelvin'],
        ['Signal-to-Noise Ratio', f'{features[5]:.2f}', '']
    ]
    
    param_table = Table(param_data, colWidths=[2.5*inch, 1.5*inch, 1.5*inch])
    param_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3f51b5')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    elements.append(param_table)
    elements.append(PageBreak())
    
    # Add the AI-generated report
    elements.append(Paragraph("DETAILED SCIENTIFIC ANALYSIS", heading_style))
    elements.append(Spacer(1, 0.2*inch))
    
    # Split the report into paragraphs and add them
    report_paragraphs = report_text.split('\n')
    for para in report_paragraphs:
        if para.strip():
            if para.strip().startswith('#') or para.strip().isupper():
                elements.append(Spacer(1, 0.1*inch))
                elements.append(Paragraph(para.strip().replace('#', '').replace('*', ''), heading_style))
            else:
                elements.append(Paragraph(para.strip().replace('*', ''), styles['Normal']))
                elements.append(Spacer(1, 0.1*inch))
    
    # Build PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer

@app.route('/')
def home():
    return render_template('test.html', 
                         class_report=class_report, 
                         conf_matrix=conf_matrix, 
                         feature_importance=feature_importance,
                         roc_data=json.dumps(roc_data),
                         feature_distributions=json.dumps(feature_distributions),
                         class_distribution=json.dumps(class_distribution))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input data from form
        feature_names = ['koi_period', 'koi_duration', 'koi_depth', 'koi_prad', 'koi_teq', 'koi_model_snr']
        
        features = [
            float(request.form['koi_period']),
            float(request.form['koi_duration']),
            float(request.form['koi_depth']),
            float(request.form['koi_prad']),
            float(request.form['koi_teq']),
            float(request.form['koi_model_snr'])
        ]
        
        # Convert to DataFrame to preserve feature names
        features_df = pd.DataFrame([features], columns=feature_names)
        
        # Scale the input
        features_scaled = scaler.transform(features_df)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        result = "Exoplanet" if prediction == 1 else "Not an Exoplanet"
        confidence = float(probability[prediction])
        
        # Generate scientific report using Gemini
        scientific_report = generate_scientific_report(features, result, confidence, feature_names)
        
        return render_template('test.html', 
                             prediction=result,
                             confidence=confidence,
                             scientific_report=scientific_report,
                             features=features,
                             feature_names=feature_names,
                             class_report=class_report,
                             conf_matrix=conf_matrix,
                             feature_importance=feature_importance,
                             roc_data=json.dumps(roc_data),
                             feature_distributions=json.dumps(feature_distributions),
                             class_distribution=json.dumps(class_distribution))
    except Exception as e:
        error = f"Invalid input. Please ensure all fields are numeric. Error: {str(e)}"
        return render_template('index.html', 
                             error=error,
                             class_report=class_report,
                             conf_matrix=conf_matrix,
                             feature_importance=feature_importance,
                             roc_data=json.dumps(roc_data),
                             feature_distributions=json.dumps(feature_distributions),
                             class_distribution=json.dumps(class_distribution))

@app.route('/download_report', methods=['POST'])
def download_report():
    try:
        # Get data from form
        report_text = request.form['report_text']
        prediction = request.form['prediction']
        confidence = float(request.form['confidence'])
        
        features = [
            float(request.form['koi_period']),
            float(request.form['koi_duration']),
            float(request.form['koi_depth']),
            float(request.form['koi_prad']),
            float(request.form['koi_teq']),
            float(request.form['koi_model_snr'])
        ]
        
        feature_names = ['koi_period', 'koi_duration', 'koi_depth', 'koi_prad', 'koi_teq', 'koi_model_snr']
        
        # Create PDF
        pdf_buffer = create_pdf_report(report_text, features, prediction, confidence, feature_names)
        
        # Generate filename with timestamp
        filename = f"exoplanet_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        
        return send_file(
            pdf_buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=filename
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/load_sample', methods=['GET'])
def load_sample():
    # Select a random sample from the dataset
    sample = random.choice(sample_data)
    return jsonify(sample)

if __name__ == '__main__':
    app.run(debug=True)