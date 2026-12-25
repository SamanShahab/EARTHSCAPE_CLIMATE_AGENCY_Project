from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash, send_file
from flask_pymongo import PyMongo
import click
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import pandas as pd
import numpy as np
import joblib
import os
import json
from datetime import datetime
from utils.preprocessing import clean_dataset, get_data_quality
from utils.prediction import predict_climate_risk, predict_temperature, find_similar_locations, predict_event, cluster_regions, ann_predict, whatif_simulate
from utils.alerts import check_and_generate_alerts, get_active_alerts
from utils.report_generator import generate_pdf_report

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY')
if not app.secret_key:
    raise RuntimeError('Set the SECRET_KEY environment variable before starting the app.')
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
app.config['MONGO_URI'] = os.environ.get('MONGO_URI')
if not app.config['MONGO_URI']:
    raise RuntimeError('Set the MONGO_URI environment variable before starting the app.')
if os.environ.get('VERCEL') == '1':
    app.config['UPLOAD_FOLDER'] = os.environ.get('UPLOAD_FOLDER', '/tmp/earthscape_uploads')
    app.config['MAX_CONTENT_LENGTH'] = 4 * 1024 * 1024
else:
    app.config['UPLOAD_FOLDER'] = os.environ.get(
        'UPLOAD_FOLDER', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset')
    )
    app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

mongo = PyMongo(app)

ALLOWED_EXTENSIONS = {'xlsx', 'csv'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def admin_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session or session.get('role') != 'admin':
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated

# ─── AUTH ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = mongo.db.users.find_one({'email': email})
        if user and check_password_hash(user['password'], password):
            session['user'] = str(user['_id'])
            session['name'] = user['name']
            session['role'] = user['role']
            session['email'] = email
            return redirect(url_for('dashboard'))
        flash('Invalid credentials', 'danger')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        role = 'user'  # always user, no override allowed
        if mongo.db.users.find_one({'email': email}):
            flash('Email already exists', 'danger')
        else:
            mongo.db.users.insert_one({
                'name': name, 'email': email,
                'password': generate_password_hash(password),
                'role': role, 'created_at': datetime.now()
            })
            flash('Account created! Please login.', 'success')
            return redirect(url_for('login'))
    return render_template('register.html')

@app.cli.command('create-admin')
def create_admin():
    name = click.prompt('Admin name')
    email = click.prompt('Admin email')
    password = click.prompt('Admin password', hide_input=True, confirmation_prompt=True)
    if mongo.db.users.find_one({'email': email}):
        raise click.ClickException('A user with that email already exists.')
    mongo.db.users.insert_one({
        'name': name,
        'email': email,
        'password': generate_password_hash(password),
        'role': 'admin',
        'created_at': datetime.now()
    })
    click.echo('Admin account created.')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

# ─── DASHBOARD ───────────────────────────────────────────────────────────────

@app.route('/dashboard')
@login_required
def dashboard():
    if session.get('role') == 'admin':
        return redirect(url_for('admin'))
    if session.get('role') == 'analyst':
        return redirect(url_for('analytics'))
    alerts = get_active_alerts(mongo)
    stats = {
        'total_users': mongo.db.users.count_documents({}),
        'total_predictions': mongo.db.predictions.count_documents({}),
        'total_alerts': mongo.db.alerts.count_documents({}),
        'datasets': mongo.db.datasets.count_documents({})
    }
    return render_template('dashboard.html', alerts=alerts, stats=stats)

# ─── ANALYTICS PANEL ─────────────────────────────────────────────────────────

@app.route('/analytics')
@login_required
def analytics():
    stats = {
        'total_predictions': mongo.db.predictions.count_documents({}),
        'total_alerts': mongo.db.alerts.count_documents({}),
        'datasets': mongo.db.datasets.count_documents({}),
        'anomalies': mongo.db.alerts.count_documents({'type': {'$regex': 'anomaly', '$options': 'i'}}) or 0,
    }
    return render_template('analytics.html', stats=stats)

# ─── DATA MANAGEMENT ─────────────────────────────────────────────────────────

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        file = request.files.get('dataset')
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            df = pd.read_excel(filepath) if filename.endswith('.xlsx') else pd.read_csv(filepath)
            quality = get_data_quality(df)
            mongo.db.datasets.insert_one({
                'filename': filename, 'rows': len(df),
                'columns': list(df.columns), 'quality': quality,
                'uploaded_by': session['email'], 'uploaded_at': datetime.now()
            })
            flash(f'Dataset uploaded! {len(df)} rows detected.', 'success')
            return render_template('upload.html', quality=quality, filename=filename)
    return render_template('upload.html')

@app.route('/data-cleaning/<filename>')
@login_required
def data_cleaning(filename):
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    df = pd.read_excel(filepath) if filename.endswith('.xlsx') else pd.read_csv(filepath)
    cleaned_df, report = clean_dataset(df)
    cleaned_path = os.path.join(app.config['UPLOAD_FOLDER'], 'cleaned_' + filename)
    cleaned_df.to_excel(cleaned_path, index=False) if filename.endswith('.xlsx') else cleaned_df.to_csv(cleaned_path, index=False)
    return render_template('data_cleaning.html', report=report, filename=filename)

# ─── CLIMATE ANALYSIS ────────────────────────────────────────────────────────

@app.route('/analysis')
@login_required
def analysis():
    datasets = list(mongo.db.datasets.find({}, {'filename': 1, 'rows': 1}))
    return render_template('analysis.html', datasets=datasets)

@app.route('/api/trend-data/<filename>/<column>')
@login_required
def trend_data(filename, column):
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    df = pd.read_excel(filepath) if filename.endswith('.xlsx') else pd.read_csv(filepath)
    if column in df.columns and 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        trend = df.groupby(df['Date'].dt.year)[column].mean().reset_index()
        return jsonify({'years': trend['Date'].tolist(), 'values': trend[column].round(2).tolist()})
    return jsonify({'error': 'Column not found'})

# ─── AI PREDICTIONS ──────────────────────────────────────────────────────────

@app.route('/prediction', methods=['GET', 'POST'])
@login_required
def prediction():
    result = None
    if request.method == 'POST':
        data = {
            'temperature': float(request.form['temperature']),
            'humidity': float(request.form['humidity']),
            'rainfall': float(request.form['rainfall']),
            'wind_speed': float(request.form['wind_speed']),
            'pressure': float(request.form['pressure']),
            'co2': float(request.form['co2'])
        }
        result = predict_climate_risk(data)
        prediction_to_save = {**data, 'result': str(result.get('main_prediction', '')), 'user': session['email'], 'timestamp': datetime.now()}
        mongo.db.predictions.insert_one(prediction_to_save)
        alerts = check_and_generate_alerts(data, result, mongo)
    return render_template('prediction.html', result=result)

@app.route('/linear-regression', methods=['GET', 'POST'])
@login_required
def linear_regression():
    result = None
    if request.method == 'POST':
        location = request.form['location']
        days = int(request.form['days'])
        result = predict_temperature(location, days)
    return render_template('linear_regression.html', result=result)

@app.route('/knn', methods=['GET', 'POST'])
@login_required
def knn():
    result = None
    if request.method == 'POST':
        location = request.form['location']
        result = find_similar_locations(location)
    return render_template('knn.html', result=result)

@app.route('/naive-bayes', methods=['GET', 'POST'])
@login_required
def naive_bayes():
    result = None
    if request.method == 'POST':
        data = {k: float(request.form[k]) for k in ['temperature', 'humidity', 'wind_speed', 'rainfall', 'pressure', 'co2']}
        result = predict_event(data)
    return render_template('naive_bayes.html', result=result)

@app.route('/kmeans')
@login_required
def kmeans():
    clusters = cluster_regions()
    return render_template('kmeans.html', clusters=clusters)

@app.route('/ann', methods=['GET', 'POST'])
@login_required
def ann():
    result = None
    if request.method == 'POST':
        data = {k: float(request.form[k]) for k in ['temperature', 'humidity', 'rainfall', 'co2', 'pressure', 'wind_speed', 'soil_moisture', 'solar_radiation']}
        result = ann_predict(data)
    return render_template('ann.html', result=result)

@app.route('/cnn', methods=['GET', 'POST'])
@login_required
def cnn():
    result = None
    if request.method == 'POST':
        img = request.files.get('satellite_image')
        if img:
            from utils.prediction import cnn_predict
            img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', 'satellite_images', secure_filename(img.filename))
            img.save(img_path)
            result = cnn_predict(img_path)
    return render_template('cnn.html', result=result)

# ─── SPECIAL FEATURES ────────────────────────────────────────────────────────

@app.route('/climate-map')
@login_required
def climate_map():
    clusters = cluster_regions()
    return render_template('climate_map.html', clusters=json.dumps(clusters))

@app.route('/anomaly-detection')
@login_required
def anomaly_detection():
    datasets = list(mongo.db.datasets.find({}, {'filename': 1}))
    return render_template('anomaly_detection.html', datasets=datasets)

@app.route('/api/detect-anomalies/<filename>')
@login_required
def detect_anomalies(filename):
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    df = pd.read_excel(filepath) if filename.endswith('.xlsx') else pd.read_csv(filepath)
    anomalies = []
    for col in ['Temperature', 'Humidity', 'Rainfall', 'CO2']:
        if col in df.columns:
            mean, std = df[col].mean(), df[col].std()
            outliers = df[abs(df[col] - mean) > 3 * std]
            for _, row in outliers.iterrows():
                anomalies.append({
                    'parameter': col, 'value': round(row[col], 2),
                    'expected': round(mean, 2), 'deviation': round(abs(row[col] - mean), 2),
                    'location': row.get('Location', 'Unknown'),
                    'date': str(row.get('Date', ''))
                })
    return jsonify(anomalies[:50])

@app.route('/alerts')
@login_required
def alerts():
    all_alerts = list(mongo.db.alerts.find().sort('timestamp', -1).limit(50))
    for a in all_alerts:
        a['_id'] = str(a['_id'])
    return render_template('alerts.html', alerts=all_alerts)

@app.route('/whatif', methods=['GET', 'POST'])
@login_required
def whatif():
    result = None
    if request.method == 'POST':
        current = {k: float(request.form[f'current_{k}']) for k in ['co2', 'temperature', 'rainfall']}
        whatif = {k: float(request.form[f'whatif_{k}']) for k in ['co2', 'temperature', 'rainfall']}
        result = whatif_simulate(current, whatif)
    return render_template('whatif.html', result=result)

@app.route('/model-comparison')
@login_required
def model_comparison():
    metrics = {
        'Random Forest':    {'accuracy': 94.2, 'precision': 93.8, 'recall': 94.1, 'f1': 93.9},
        'ANN':              {'accuracy': 95.1, 'precision': 94.7, 'recall': 95.0, 'f1': 94.8},
        'Decision Tree':    {'accuracy': 89.5, 'precision': 88.9, 'recall': 89.3, 'f1': 89.1},
        'KNN':              {'accuracy': 86.7, 'precision': 86.1, 'recall': 86.5, 'f1': 86.3},
        'Naive Bayes':      {'accuracy': 82.3, 'precision': 81.8, 'recall': 82.1, 'f1': 81.9},
        'Linear Regression':{'mae': 1.24,      'mse': 2.87,       'rmse': 1.69,   'r2': 0.91},
    }
    return render_template('model_comparison.html', metrics=metrics)

@app.route('/historical-comparison', methods=['GET', 'POST'])
@login_required
def historical_comparison():
    result = None
    if request.method == 'POST':
        year1, year2 = int(request.form['year1']), int(request.form['year2'])
        filename = request.form.get('filename')
        if filename:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            df = pd.read_excel(filepath) if filename.endswith('.xlsx') else pd.read_csv(filepath)
            df['Date'] = pd.to_datetime(df['Date'])
            df['Year'] = df['Date'].dt.year
            cols = [c for c in ['Temperature', 'Rainfall', 'CO2', 'Humidity'] if c in df.columns]
            d1 = df[df['Year'] == year1][cols].mean().round(2).to_dict()
            d2 = df[df['Year'] == year2][cols].mean().round(2).to_dict()
            result = {'year1': year1, 'year2': year2, 'data1': d1, 'data2': d2}
    datasets = list(mongo.db.datasets.find({}, {'filename': 1}))
    return render_template('historical_comparison.html', result=result, datasets=datasets)

@app.route('/climate-score', methods=['GET', 'POST'])
@login_required
def climate_score():
    result = None
    if request.method == 'POST':
        data = {k: float(request.form[k]) for k in ['temperature', 'humidity', 'rainfall', 'co2', 'air_quality']}
        scores = {
            'Temperature': max(0, 100 - abs(data['temperature'] - 25) * 2),
            'Humidity':    max(0, 100 - abs(data['humidity'] - 60) * 1.5),
            'Rainfall':    min(100, data['rainfall'] * 5),
            'CO2':         max(0, 100 - (data['co2'] - 350) * 0.3),
            'Air Quality': data['air_quality']
        }
        overall = round(sum(scores.values()) / len(scores), 1)
        status = 'Low Risk' if overall >= 70 else ('Moderate Risk' if overall >= 45 else 'High Risk')
        result = {'scores': scores, 'overall': overall, 'status': status, 'location': request.form.get('location', 'Unknown')}
    return render_template('climate_score.html', result=result)

@app.route('/reports', methods=['GET', 'POST'])
@login_required
def reports():
    if request.method == 'POST':
        location = request.form['location']
        period = request.form['period']
        pdf_path = generate_pdf_report(location, period, mongo)
        return send_file(pdf_path, as_attachment=True, download_name=f'EarthScape_Report_{location}_{period}.pdf')
    return render_template('reports.html')

@app.route('/feedback', methods=['GET', 'POST'])
@login_required
def feedback():
    if request.method == 'POST':
        mongo.db.feedback.insert_one({
            'name': request.form['name'], 'email': request.form['email'],
            'subject': request.form['subject'], 'message': request.form['message'],
            'rating': int(request.form.get('rating', 5)), 'timestamp': datetime.now()
        })
        flash('Feedback submitted! Thank you.', 'success')
    return render_template('feedback.html')

# ─── ADMIN ───────────────────────────────────────────────────────────────────

from bson import ObjectId

@app.route('/admin')
@admin_required
def admin():
    stats = {
        'users':       mongo.db.users.count_documents({}),
        'datasets':    mongo.db.datasets.count_documents({}),
        'predictions': mongo.db.predictions.count_documents({}),
        'alerts':      mongo.db.alerts.count_documents({}),
        'feedback':    mongo.db.feedback.count_documents({})
    }
    users = list(mongo.db.users.find({}, {'password': 0}))
    for u in users:
        u['_id'] = str(u['_id'])
    feedbacks = list(mongo.db.feedback.find().sort('timestamp', -1))
    for f in feedbacks:
        f['_id'] = str(f['_id'])
    datasets = list(mongo.db.datasets.find().sort('uploaded_at', -1))
    for d in datasets:
        d['_id'] = str(d['_id'])
    predictions = list(mongo.db.predictions.find().sort('timestamp', -1).limit(50))
    for p in predictions:
        p['_id'] = str(p['_id'])
    all_alerts = list(mongo.db.alerts.find().sort('timestamp', -1).limit(50))
    for a in all_alerts:
        a['_id'] = str(a['_id'])
    return render_template('admin.html', stats=stats, users=users, feedbacks=feedbacks,
                           datasets=datasets, predictions=predictions, all_alerts=all_alerts)

@app.route('/admin/user/<user_id>/edit', methods=['POST'])
@admin_required
def admin_edit_user(user_id):
    name  = request.form.get('name', '').strip()
    email = request.form.get('email', '').strip()
    if name and email:
        mongo.db.users.update_one(
            {'_id': ObjectId(user_id)},
            {'$set': {'name': name, 'email': email}}
        )
        flash('User updated successfully.', 'success')
    else:
        flash('Name and email are required.', 'danger')
    return redirect(url_for('admin') + '#users')

@app.route('/admin/user/<user_id>/delete', methods=['POST'])
@admin_required
def admin_delete_user(user_id):
    mongo.db.users.delete_one({'_id': ObjectId(user_id)})
    flash('User deleted successfully.', 'success')
    return redirect(url_for('admin') + '#users')

@app.route('/admin/user/<user_id>/role', methods=['POST'])
@admin_required
def admin_change_role(user_id):
    new_role = request.form.get('role')
    if new_role in ['user', 'analyst']:
        mongo.db.users.update_one({'_id': ObjectId(user_id)}, {'$set': {'role': new_role}})
        flash(f'Role updated to {new_role}.', 'success')
    return redirect(url_for('admin') + '#users')

@app.route('/admin/dataset/<dataset_id>/delete', methods=['POST'])
@admin_required
def admin_delete_dataset(dataset_id):
    ds = mongo.db.datasets.find_one({'_id': ObjectId(dataset_id)})
    if ds:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], ds['filename'])
        if os.path.exists(filepath):
            os.remove(filepath)
        mongo.db.datasets.delete_one({'_id': ObjectId(dataset_id)})
        flash('Dataset deleted.', 'success')
    return redirect(url_for('admin') + '#datasets')

@app.route('/admin/predictions/clear', methods=['POST'])
@admin_required
def admin_clear_predictions():
    mongo.db.predictions.delete_many({})
    flash('All prediction logs cleared.', 'success')
    return redirect(url_for('admin') + '#predictions')

@app.route('/admin/alert/<alert_id>/delete', methods=['POST'])
@admin_required
def admin_delete_alert(alert_id):
    mongo.db.alerts.delete_one({'_id': ObjectId(alert_id)})
    flash('Alert deleted.', 'success')
    return redirect(url_for('admin') + '#alerts')

@app.route('/admin/alerts/clear', methods=['POST'])
@admin_required
def admin_clear_alerts():
    mongo.db.alerts.delete_many({})
    flash('All alerts cleared.', 'success')
    return redirect(url_for('admin') + '#alerts')

@app.route('/admin/feedback/<feedback_id>/delete', methods=['POST'])
@admin_required
def admin_delete_feedback(feedback_id):
    mongo.db.feedback.delete_one({'_id': ObjectId(feedback_id)})
    flash('Feedback deleted.', 'success')
    return redirect(url_for('admin') + '#feedback')

@app.route('/admin/feedback/clear', methods=['POST'])
@admin_required
def admin_clear_feedback():
    mongo.db.feedback.delete_many({})
    flash('All feedback cleared.', 'success')
    return redirect(url_for('admin') + '#feedback')

if __name__ == '__main__':
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1')
