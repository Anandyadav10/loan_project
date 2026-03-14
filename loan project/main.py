from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from datetime import datetime
import json
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Global variables for ML model
model = None
scaler = None

def load_or_create_model():
    """Load existing model or create a new one"""
    global model, scaler
    
    model_path = 'loan_model.pkl'
    scaler_path = 'loan_scaler.pkl'
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            logger.info("Loaded existing ML model")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            model = None
            scaler = None
    
    if model is None:
        logger.info("Creating new ML model...")
        create_ml_model()

def create_ml_model():
    """Create and train a simple ML model for loan approval"""
    global model, scaler
    
    try:
        # Sample training data (in a real application, you'd use historical data)
        training_data = {
            'credit_score': [750, 650, 550, 800, 600, 700, 450, 780, 620, 580, 720, 680, 520, 760, 640],
            'annual_income': [75000, 45000, 35000, 120000, 40000, 65000, 25000, 95000, 50000, 38000, 70000, 55000, 30000, 85000, 48000],
            'debt_to_income_ratio': [25, 35, 45, 20, 40, 30, 55, 22, 38, 48, 28, 32, 52, 24, 36],
            'employment_years': [5, 2, 1, 10, 1, 4, 0.5, 8, 3, 1.5, 6, 3.5, 0.8, 7, 2.5],
            'loan_amount': [25000, 15000, 10000, 50000, 12000, 20000, 8000, 35000, 18000, 9000, 22000, 16000, 7000, 28000, 14000],
            'approved': [1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0]
        }
        
        df = pd.DataFrame(training_data)
        
        # Features and target
        X = df[['credit_score', 'annual_income', 'debt_to_income_ratio', 'employment_years', 'loan_amount']]
        y = df['approved']
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)
        
        # Save model
        with open('loan_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        with open('loan_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
            
        logger.info("ML model created and trained successfully")
        
    except Exception as e:
        logger.error(f"Error creating ML model: {e}")
        model = None
        scaler = None

def predict_loan_approval(application_data):
    """Use ML model to predict loan approval probability"""
    try:
        if model is None or scaler is None:
            logger.warning("ML model not available, using rule-based logic")
            return rule_based_approval(application_data)
        
        # Prepare features
        features = np.array([[
            float(application_data.get('creditScore', 0)),
            float(application_data.get('annualIncome', 0)),
            calculate_debt_to_income_ratio(application_data),
            float(application_data.get('yearsAtJob', 0)),
            float(application_data.get('loanAmount', 0))
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Get prediction and probability
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        return {
            'approved': bool(prediction),
            'confidence': float(max(probability)),
            'method': 'ml_model'
        }
        
    except Exception as e:
        logger.error(f"Error in ML prediction: {e}")
        return rule_based_approval(application_data)

def rule_based_approval(application_data):
    """Rule-based loan approval logic"""
    try:
        credit_score = int(application_data.get('creditScore', 0))
        annual_income = float(application_data.get('annualIncome', 0))
        monthly_debt = float(application_data.get('monthlyDebt', 0))
        monthly_housing = float(application_data.get('monthlyHousing', 0))
        loan_amount = float(application_data.get('loanAmount', 0))
        bankruptcy = application_data.get('bankruptcy', 'no')
        employment_years = float(application_data.get('yearsAtJob', 0))
        
        # Calculate debt-to-income ratio
        monthly_income = annual_income / 12
        total_monthly_debt = monthly_debt + monthly_housing
        debt_to_income_ratio = (total_monthly_debt / monthly_income) * 100 if monthly_income > 0 else 100
        
        # Approval criteria
        approved = True
        reasons = []
        
        if credit_score < 600:
            approved = False
            reasons.append("Credit score below 600")
        
        if debt_to_income_ratio > 45:
            approved = False
            reasons.append("Debt-to-income ratio exceeds 45%")
        
        if bankruptcy == 'yes':
            approved = False
            reasons.append("Recent bankruptcy filing")
        
        if employment_years < 1:
            approved = False
            reasons.append("Insufficient employment history")
        
        if loan_amount > annual_income * 0.5:
            approved = False
            reasons.append("Loan amount exceeds 50% of annual income")
        
        # Calculate confidence based on how close to thresholds
        confidence = 0.8 if approved else 0.7
        
        return {
            'approved': approved,
            'confidence': confidence,
            'reasons': reasons,
            'debt_to_income_ratio': debt_to_income_ratio,
            'method': 'rule_based'
        }
        
    except Exception as e:
        logger.error(f"Error in rule-based approval: {e}")
        return {
            'approved': False,
            'confidence': 0.5,
            'reasons': ['Error in processing application'],
            'method': 'error'
        }

def calculate_debt_to_income_ratio(application_data):
    """Calculate debt-to-income ratio"""
    try:
        annual_income = float(application_data.get('annualIncome', 0))
        monthly_debt = float(application_data.get('monthlyDebt', 0))
        monthly_housing = float(application_data.get('monthlyHousing', 0))
        
        monthly_income = annual_income / 12
        total_monthly_debt = monthly_debt + monthly_housing
        
        return (total_monthly_debt / monthly_income) * 100 if monthly_income > 0 else 100
        
    except Exception as e:
        logger.error(f"Error calculating DTI ratio: {e}")
        return 100

def save_application_to_csv(application_data, result):
    """Save application data and result to CSV file"""
    try:
        filename = 'loan_applications.csv'
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Prepare data row
        row_data = {
            'timestamp': timestamp,
            'application_id': f"APP{int(datetime.now().timestamp())}",
            'first_name': application_data.get('firstName', ''),
            'last_name': application_data.get('lastName', ''),
            'email': application_data.get('email', ''),
            'phone': application_data.get('phone', ''),
            'date_of_birth': application_data.get('dateOfBirth', ''),
            'employment_status': application_data.get('employmentStatus', ''),
            'employer_name': application_data.get('employerName', ''),
            'job_title': application_data.get('jobTitle', ''),
            'annual_income': application_data.get('annualIncome', 0),
            'years_at_job': application_data.get('yearsAtJob', 0),
            'loan_amount': application_data.get('loanAmount', 0),
            'loan_purpose': application_data.get('loanPurpose', ''),
            'credit_score': application_data.get('creditScore', 0),
            'monthly_debt': application_data.get('monthlyDebt', 0),
            'monthly_housing': application_data.get('monthlyHousing', 0),
            'bankruptcy': application_data.get('bankruptcy', 'no'),
            'approved': result.get('approved', False),
            'confidence': result.get('confidence', 0),
            'method': result.get('method', 'unknown'),
            'reasons': '; '.join(result.get('reasons', [])),
            'debt_to_income_ratio': result.get('debt_to_income_ratio', 0)
        }
        
        # Create DataFrame
        df = pd.DataFrame([row_data])
        
        # Append to existing file or create new one
        if os.path.exists(filename):
            df.to_csv(filename, mode='a', header=False, index=False)
        else:
            df.to_csv(filename, index=False)
            
        logger.info(f"Application saved to {filename}")
        
    except Exception as e:
        logger.error(f"Error saving application to CSV: {e}")

@app.route('/')
def index():
    """Render the main loan application page"""
    return render_template('index.html')

@app.route('/api/submit-application', methods=['POST'])
def submit_application():
    """Handle loan application submission"""
    try:
        # Get application data
        application_data = request.json
        
        if not application_data:
            return jsonify({'error': 'No data provided'}), 400
        
        logger.info(f"Received application from {application_data.get('email', 'unknown')}")
        
        # Process application with ML model or rules
        result = predict_loan_approval(application_data)
        
        # Save application data
        save_application_to_csv(application_data, result)
        
        # Prepare response
        response = {
            'success': True,
            'application_id': f"APP{int(datetime.now().timestamp())}",
            'result': result,
            'message': 'Application processed successfully'
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error processing application: {e}")
        return jsonify({
            'success': False,
            'error': 'Internal server error',
            'message': str(e)
        }), 500

@app.route('/api/application-status/<application_id>')
def get_application_status(application_id):
    """Get status of a specific application"""
    try:
        # In a real application, you'd query a database
        # For now, return a mock response
        return jsonify({
            'application_id': application_id,
            'status': 'processing',
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        logger.error(f"Error getting application status: {e}")
        return jsonify({'error': 'Application not found'}), 404

@app.route('/api/statistics')
def get_statistics():
    """Get loan application statistics"""
    try:
        filename = 'loan_applications.csv'
        
        if not os.path.exists(filename):
            return jsonify({
                'total_applications': 0,
                'approved_count': 0,
                'rejected_count': 0,
                'approval_rate': 0
            })
        
        # Read data
        df = pd.read_csv(filename)
        
        # Calculate statistics
        total = len(df)
        approved = len(df[df['approved'] == True])
        rejected = len(df[df['approved'] == False])
        approval_rate = (approved / total * 100) if total > 0 else 0
        
        # Average credit scores
        avg_credit_approved = df[df['approved'] == True]['credit_score'].mean() if approved > 0 else 0
        avg_credit_rejected = df[df['approved'] == False]['credit_score'].mean() if rejected > 0 else 0
        
        return jsonify({
            'total_applications': total,
            'approved_count': approved,
            'rejected_count': rejected,
            'approval_rate': round(approval_rate, 2),
            'avg_credit_score_approved': round(avg_credit_approved, 1),
            'avg_credit_score_rejected': round(avg_credit_rejected, 1),
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        return jsonify({'error': 'Error calculating statistics'}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Load or create ML model
    load_or_create_model()
    
    # Run the application
    app.run(debug=True, host='0.0.0.0', port=5000)