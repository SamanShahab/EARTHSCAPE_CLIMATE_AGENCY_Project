from datetime import datetime

ALERT_THRESHOLDS = {
    'temperature': {'high': 40, 'extreme': 45},
    'humidity': {'high': 85},
    'rainfall': {'high': 100},
    'co2': {'high': 450},
    'wind_speed': {'high': 60}
}

ALERT_MESSAGES = {
    'Heatwave':     {'icon': '🔥', 'color': 'danger',  'actions': ['Avoid outdoor activities', 'Stay hydrated', 'Monitor elderly']},
    'Heavy Rain':   {'icon': '🌧️', 'color': 'primary', 'actions': ['Avoid low-lying areas', 'Check drainage']},
    'Flood Risk':   {'icon': '🌊', 'color': 'primary', 'actions': ['Evacuate flood zones', 'Emergency services on standby']},
    'Drought':      {'icon': '🌵', 'color': 'warning', 'actions': ['Conserve water', 'Monitor crops']},
    'Storm':        {'icon': '🌪️', 'color': 'danger',  'actions': ['Stay indoors', 'Secure loose objects']},
    'High CO2':     {'icon': '🌫️', 'color': 'warning', 'actions': ['Reduce emissions', 'Increase ventilation']},
    'Extreme Temp': {'icon': '🌡️', 'color': 'danger',  'actions': ['Emergency cooling centers', 'Health advisory issued']},
}

def check_and_generate_alerts(data, prediction_result, mongo):
    alerts = []
    t = ALERT_THRESHOLDS

    if data.get('temperature', 0) >= t['temperature']['extreme']:
        alerts.append(_make_alert('Extreme Temp', data, 'Extreme temperature detected', 'Critical'))
    elif data.get('temperature', 0) >= t['temperature']['high']:
        alerts.append(_make_alert('Heatwave', data, 'Heatwave conditions detected', 'High'))

    if data.get('rainfall', 0) >= t['rainfall']['high']:
        alerts.append(_make_alert('Heavy Rain', data, 'Heavy rainfall detected', 'High'))
        alerts.append(_make_alert('Flood Risk', data, 'Flood risk elevated', 'High'))

    if data.get('co2', 0) >= t['co2']['high']:
        alerts.append(_make_alert('High CO2', data, 'CO2 levels above safe threshold', 'Medium'))

    if data.get('wind_speed', 0) >= t['wind_speed']['high']:
        alerts.append(_make_alert('Storm', data, 'High wind speed - storm risk', 'High'))

    if prediction_result and prediction_result.get('main_prediction') == 'High':
        for alert in alerts:
            alert['ml_confirmed'] = True

    for alert in alerts:
        mongo.db.alerts.insert_one(alert)

    return alerts

def _make_alert(alert_type, data, message, severity):
    info = ALERT_MESSAGES.get(alert_type, {'icon': '⚠️', 'color': 'warning', 'actions': []})
    safe_data = {k: float(v) for k, v in data.items()}
    return {
        'type': alert_type,
        'message': message,
        'severity': severity,
        'icon': info['icon'],
        'color': info['color'],
        'actions': info['actions'],
        'data': safe_data,
        'timestamp': datetime.now(),
        'active': True
    }

def get_active_alerts(mongo):
    alerts = list(mongo.db.alerts.find({'active': True}).sort('timestamp', -1).limit(10))
    for a in alerts:
        a['_id'] = str(a['_id'])
    return alerts
