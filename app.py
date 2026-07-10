from flask import Flask, render_template, request, redirect, url_for, session, send_file 
import sqlite3
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import io
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Load trained model
with open('sleep_lr_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Mappings
gender_map = {'Male': 1, 'Female': 0, 'Other': 2}
meal_map = {'Early': 0, 'Normal': 1, 'Late': 2}
schedule_map = {'Regular': 1, 'Irregular': 0}

# Initialize DB
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE,
                  password TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS sleep_data
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_id INTEGER,
                  timestamp TEXT,
                  age INTEGER,
                  gender TEXT,
                  weight REAL,
                  bmi REAL,
                  caffeine REAL,
                  alcohol REAL,
                  meal TEXT,
                  exercise REAL,
                  stress REAL,
                  screen REAL,
                  schedule TEXT,
                  duration REAL,
                  prediction REAL,
                  FOREIGN KEY(user_id) REFERENCES users(id))''')
    conn.commit()
    conn.close()

init_db()

# --------------------- ROUTES ---------------------

@app.route('/')
def index():
    return render_template('index.html')

# --------------------- SIGNUP ---------------------
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        try:
            c.execute('INSERT INTO users (username, password) VALUES (?, ?)', (username, password))
            conn.commit()
            conn.close()
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            conn.close()
            return "Username already exists!"
    return render_template('signup.html')

# --------------------- LOGIN ---------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('SELECT id FROM users WHERE username=? AND password=?', (username, password))
        user = c.fetchone()
        conn.close()
        if user:
            session['user_id'] = user[0]
            session['username'] = username
            return redirect(url_for('form'))
        else:
            return "Invalid credentials!"
    return render_template('login.html')

# --------------------- LOGOUT ---------------------
@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

# --------------------- FORM ---------------------
@app.route('/form', methods=['GET', 'POST'])
def form():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        # Read form
        age = int(request.form['age'])
        gender = request.form['gender']
        weight = float(request.form['weight'])
        bmi = float(request.form['bmi'])
        caffeine = float(request.form['caffeine'])
        alcohol = float(request.form['alcohol'])
        meal = request.form['meal']
        exercise = float(request.form['exercise'])
        stress = float(request.form['stress'])
        screen = float(request.form['screen'])
        schedule = request.form['schedule']
        duration = float(request.form['duration'])

        # Prepare DataFrame for prediction
        X = pd.DataFrame([{
            'Age': age,
            'Gender': gender_map.get(gender, 0),
            'Weight': weight,
            'BMI': bmi,
            'CaffeineIntake_mg': caffeine,
            'AlcoholConsumption_days_week': alcohol,
            'MealTiming': meal_map.get(meal,1),
            'ExerciseFrequency_days_week': exercise,
            'StressLevel': stress,
            'ScreenTime_hours': screen,
            'SleepScheduleConsistency': schedule_map.get(schedule,1),
            'SleepDurationPreference_hours': duration
        }])
        prediction = model.predict(X)[0]

        # Generate recommendation based on prediction
        if prediction >= 80:
            recommendation = "Great! Keep maintaining your healthy sleep habits."
        elif 60 <= prediction < 80:
            recommendation = "Good, but try to reduce screen time before bed and manage stress by doing exercise"
        elif 40 <= prediction < 60:
            recommendation = "Fair. Consider regular exercise and avoid late meals take food at correct time."
        else:
            recommendation = "Poor sleep quality. Focus on consistent sleep schedule, reduce caffeine and screen time, and manage stress."

        # Save to DB
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('''INSERT INTO sleep_data (user_id,timestamp,age,gender,weight,bmi,caffeine,alcohol,meal,exercise,stress,screen,schedule,duration,prediction)
                     VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                  (session['user_id'], datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   age, gender, weight, bmi, caffeine, alcohol, meal, exercise, stress, screen, schedule, duration, prediction))
        conn.commit()
        conn.close()

        return render_template('result.html', prediction=round(prediction,2), recommendation=recommendation)

    return render_template('form.html')

#--------------------- HISTORY ---------------------
@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('SELECT * FROM sleep_data WHERE user_id=? ORDER BY timestamp DESC', (session['user_id'],))
    history_data = c.fetchall()
    conn.close()
    return render_template('history.html', history=history_data)

# --------------------- VISUALIZATION ---------------------
@app.route('/visualize')
def visualize():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    conn = sqlite3.connect('users.db')
    df = pd.read_sql_query('SELECT * FROM sleep_data WHERE user_id=?', conn, params=(session['user_id'],))
    conn.close()

    plt.figure(figsize=(8,4))
    plt.plot(pd.to_datetime(df['timestamp']), df['prediction'], marker='o', color='purple')
    plt.title('Sleep Quality Over Time')
    plt.xlabel('Date')
    plt.ylabel('Sleep Score')
    plt.grid(True)
    plt.tight_layout()

    # Save plot to BytesIO
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()
    return send_file(img, mimetype='image/png')

# --------------------- RUN APP ---------------------
if __name__ == '__main__':
    app.run(debug=True)
