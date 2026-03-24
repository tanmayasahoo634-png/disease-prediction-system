from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, send_file
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import DataRequired, Email, Length, EqualTo
import joblib
import numpy as np
from pymongo import MongoClient
from datetime import datetime
import os
import bcrypt
from bson import ObjectId
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import io

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'your-secret-key-change-in-production')

# Flask-Login setup
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Load ML model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model", "disease_model.pkl")
model = joblib.load(model_path)

# MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["diseaseDB"]
predictions_collection = db["predictions"]
users_collection = db["users"]

# User Class
class User(UserMixin):
    def __init__(self, user_data):
        self.id = str(user_data['_id'])
        self.email = user_data['email']
        self.name = user_data['name']

@login_manager.user_loader
def load_user(user_id):
    try:
        user_data = users_collection.find_one({'_id': ObjectId(user_id)})
        return User(user_data) if user_data else None
    except:
        return None

# Registration Form
class RegistrationForm(FlaskForm):
    name = StringField('Full Name', validators=[DataRequired(), Length(min=2, max=100)])
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired(), Length(min=6)])
    confirm_password = PasswordField('Confirm Password', validators=[DataRequired(), EqualTo('password')])
    submit = SubmitField('Register')

# Login Form
class LoginForm(FlaskForm):
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired()])
    submit = SubmitField('Login')

# Home
@app.route("/")
def home():
    return render_template("index.html")

# Register
@app.route("/register", methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    
    form = RegistrationForm()
    if form.validate_on_submit():
        existing_user = users_collection.find_one({'email': form.email.data})
        if existing_user:
            flash('Email already registered. Please login instead.', 'error')
            return redirect(url_for('login'))
        
        hashed_password = bcrypt.hashpw(form.password.data.encode('utf-8'), bcrypt.gensalt())
        
        user_data = {
            'name': form.name.data,
            'email': form.email.data,
            'password': hashed_password,
            'created_at': datetime.now()
        }
        users_collection.insert_one(user_data)
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html', form=form)

# Login
@app.route("/login", methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    
    form = LoginForm()
    if form.validate_on_submit():
        user_data = users_collection.find_one({'email': form.email.data})
        if user_data and bcrypt.checkpw(form.password.data.encode('utf-8'), user_data['password']):
            user = User(user_data)
            login_user(user)
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid email or password.', 'error')
    
    return render_template('login.html', form=form)

# Logout
@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

# Prediction
@app.route("/predict", methods=["POST"])
@login_required
def predict():
    data = request.get_json()

    symptoms = [
        int(data["fever"]),
        int(data["headache"]),
        int(data["cough"]),
        int(data["fatigue"]),
        int(data["vomiting"])
    ]

    symptoms_array = np.array([symptoms])
    prediction = model.predict(symptoms_array)[0]

    record = {
        "user_id": current_user.id,
        "user_name": current_user.name,
        "user_email": current_user.email,
        "fever": symptoms[0],
        "headache": symptoms[1],
        "cough": symptoms[2],
        "fatigue": symptoms[3],
        "vomiting": symptoms[4],
        "prediction": prediction,
        "date": datetime.now()
    }
    result = predictions_collection.insert_one(record)

    return jsonify({"disease": prediction, "prediction_id": str(result.inserted_id)})

# History
@app.route("/history")
@login_required
def history():
    records = list(predictions_collection.find({"user_id": current_user.id}).sort("date", -1))
    return render_template("history.html", records=records)

# PDF Report Download
@app.route("/download_report/<prediction_id>")
@login_required
def download_report(prediction_id):
    # Get prediction details from database
    prediction_data = predictions_collection.find_one({'_id': ObjectId(prediction_id), 'user_id': current_user.id})
    
    if not prediction_data:
        flash('Prediction not found.', 'error')
        return redirect(url_for('home'))

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)

    # Header
    c.setFont("Helvetica-Bold", 16)
    c.drawString(100, 750, "Disease Prediction Report")
    
    c.setFont("Helvetica", 12)
    c.drawString(100, 720, f"Patient Name: {prediction_data['user_name']}")
    c.drawString(100, 700, f"Patient Email: {prediction_data['user_email']}")
    c.drawString(100, 680, f"Predicted Disease: {prediction_data['prediction']}")
    c.drawString(100, 660, f"Date: {prediction_data['date'].strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Symptoms section
    c.setFont("Helvetica-Bold", 14)
    c.drawString(100, 620, "Symptoms Reported:")
    
    c.setFont("Helvetica", 12)
    symptoms = []
    if prediction_data['fever']: symptoms.append("Fever")
    if prediction_data['headache']: symptoms.append("Headache") 
    if prediction_data['cough']: symptoms.append("Cough")
    if prediction_data['fatigue']: symptoms.append("Fatigue")
    if prediction_data['vomiting']: symptoms.append("Vomiting")
    
    y_pos = 600
    for symptom in symptoms:
        c.drawString(120, y_pos, f"• {symptom}")
        y_pos -= 20
    
    # Footer
    c.setFont("Helvetica-Oblique", 10)
    c.drawString(100, 100, "This is an AI-generated prediction. Please consult a healthcare professional for accurate diagnosis.")
    c.drawString(100, 80, "Generated by Health Predict System")

    c.save()
    buffer.seek(0)

    return send_file(buffer, as_attachment=True, download_name=f"disease_report_{prediction_data['date'].strftime('%Y%m%d_%H%M%S')}.pdf", mimetype='application/pdf')

if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "False").lower() == "true"
    app.run(debug=debug_mode)