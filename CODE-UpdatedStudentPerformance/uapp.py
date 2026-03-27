# app.py - Complete Student Performance Monitoring System (FIXED)
import os
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import xgboost as xgb
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import random
import json
from scipy import stats
from collections import Counter

app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-in-production'
app.config['DATABASE'] = 'student_monitoring.db'

# Global variables for ML models
ml_models = {
    'logistic_regression': None,
    'decision_tree': None,
    'random_forest': None,
    'xgboost': None
}
scaler = StandardScaler()
risk_engine = None

# Database initialization
def init_db():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Users table
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  email TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  role TEXT NOT NULL,
                  name TEXT,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    
    # Students table
    c.execute('''CREATE TABLE IF NOT EXISTS students
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_id INTEGER UNIQUE,
                  student_id TEXT UNIQUE,
                  name TEXT,
                  age INTEGER,
                  gender TEXT,
                  category TEXT,
                  admission_type TEXT,
                  hometown TEXT,
                  department TEXT,
                  semester INTEGER,
                  attendance_percentage FLOAT,
                  cgpa FLOAT,
                  internal_marks FLOAT,
                  backlogs INTEGER,
                  previous_academic_score FLOAT,
                  family_income FLOAT,
                  parent_education TEXT,
                  scholarship_status TEXT,
                  part_time_job TEXT,
                  internet_access TEXT,
                  study_hours_per_day FLOAT,
                  extracurricular_participation TEXT,
                  library_usage TEXT,
                  class_participation TEXT,
                  counseling_sessions INTEGER,
                  stress_level TEXT,
                  motivation_level TEXT,
                  peer_support TEXT,
                  mental_health_support TEXT,
                  risk_score FLOAT DEFAULT 0,
                  risk_level TEXT DEFAULT 'Low',
                  last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                  FOREIGN KEY (user_id) REFERENCES users (id))''')
    
    # Teachers table
    c.execute('''CREATE TABLE IF NOT EXISTS teachers
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_id INTEGER UNIQUE,
                  name TEXT,
                  department TEXT,
                  qualification TEXT,
                  experience INTEGER,
                  FOREIGN KEY (user_id) REFERENCES users (id))''')
    
    # Parents table
    c.execute('''CREATE TABLE IF NOT EXISTS parents
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_id INTEGER UNIQUE,
                  name TEXT,
                  student_id INTEGER,
                  email TEXT,
                  phone TEXT,
                  FOREIGN KEY (user_id) REFERENCES users (id),
                  FOREIGN KEY (student_id) REFERENCES students (id))''')
    
    # Quiz table
    c.execute('''CREATE TABLE IF NOT EXISTS quizzes
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  student_id INTEGER,
                  subject TEXT,
                  quiz_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                  score FLOAT,
                  total_questions INTEGER,
                  difficulty TEXT,
                  FOREIGN KEY (student_id) REFERENCES students (id))''')
    
    # Study schedule table
    c.execute('''CREATE TABLE IF NOT EXISTS study_schedule
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  student_id INTEGER,
                  day_of_week INTEGER,
                  subject TEXT,
                  start_time TEXT,
                  end_time TEXT,
                  topic TEXT,
                  completed BOOLEAN DEFAULT 0,
                  FOREIGN KEY (student_id) REFERENCES students (id))''')
    
    # Attendance tracking
    c.execute('''CREATE TABLE IF NOT EXISTS attendance
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  student_id INTEGER,
                  date DATE,
                  status TEXT,
                  subject TEXT,
                  FOREIGN KEY (student_id) REFERENCES students (id))''')
    
    # Login activity tracking
    c.execute('''CREATE TABLE IF NOT EXISTS login_activity
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_id INTEGER,
                  login_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                  logout_time TIMESTAMP,
                  FOREIGN KEY (user_id) REFERENCES users (id))''')
    
    # Quiz questions
    c.execute('''CREATE TABLE IF NOT EXISTS quiz_questions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  subject TEXT,
                  difficulty TEXT,
                  question TEXT,
                  option_a TEXT,
                  option_b TEXT,
                  option_c TEXT,
                  option_d TEXT,
                  correct_answer TEXT,
                  explanation TEXT)''')
    
    # Teacher-student meetings
    c.execute('''CREATE TABLE IF NOT EXISTS meetings
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  teacher_id INTEGER,
                  student_id INTEGER,
                  meeting_date DATE,
                  meeting_time TEXT,
                  agenda TEXT,
                  meeting_type TEXT DEFAULT 'Academic Review',
                  status TEXT DEFAULT 'Scheduled',
                  FOREIGN KEY (teacher_id) REFERENCES teachers (id),
                  FOREIGN KEY (student_id) REFERENCES students (id))''')
    
    # Risk history for trend analysis
    c.execute('''CREATE TABLE IF NOT EXISTS risk_history
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  student_id INTEGER,
                  risk_score FLOAT,
                  risk_level TEXT,
                  recorded_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                  FOREIGN KEY (student_id) REFERENCES students (id))''')
    
    # Risk escalations table
    c.execute('''CREATE TABLE IF NOT EXISTS risk_escalations
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  student_id INTEGER,
                  rule_name TEXT,
                  action TEXT,
                  priority INTEGER,
                  escalated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                  resolved BOOLEAN DEFAULT 0,
                  FOREIGN KEY (student_id) REFERENCES students (id))''')
    
    # Learning patterns table
    c.execute('''CREATE TABLE IF NOT EXISTS learning_patterns
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  student_id INTEGER,
                  pattern_group INTEGER,
                  analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                  FOREIGN KEY (student_id) REFERENCES students (id))''')
    
    conn.commit()
    conn.close()

# Initialize database on startup
init_db()

# Context processor for templates
@app.context_processor
def utility_processor():
    def now():
        return datetime.now()
    return dict(now=now)

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login first', 'error')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Role-based access decorator
def role_required(*roles):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if session.get('role') not in roles:
                flash('Access denied', 'error')
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email = request.form['email']
        password = generate_password_hash(request.form['password'])
        role = request.form['role']
        name = request.form['name']
        
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        try:
            c.execute("INSERT INTO users (email, password, role, name) VALUES (?, ?, ?, ?)",
                     (email, password, role, name))
            user_id = c.lastrowid
            conn.commit()
            
            # Create role-specific record
            if role == 'student':
                c.execute("INSERT INTO students (user_id, student_id, name) VALUES (?, ?, ?)",
                         (user_id, f"STU{user_id:04d}", name))
            elif role == 'teacher':
                c.execute("INSERT INTO teachers (user_id, name) VALUES (?, ?)", (user_id, name))
            elif role == 'parent':
                c.execute("INSERT INTO parents (user_id, name, email) VALUES (?, ?, ?)", 
                         (user_id, name, email))
            
            conn.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Email already exists', 'error')
        finally:
            conn.close()
    
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE email = ?", (email,))
        user = c.fetchone()
        conn.close()
        
        if user and check_password_hash(user[2], password):
            session['user_id'] = user[0]
            session['email'] = user[1]
            session['role'] = user[3]
            session['name'] = user[4]
            
            # Log login activity
            conn = sqlite3.connect(app.config['DATABASE'])
            c = conn.cursor()
            c.execute("INSERT INTO login_activity (user_id) VALUES (?)", (user[0],))
            conn.commit()
            conn.close()
            
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    # Update logout time
    if 'user_id' in session:
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        c.execute("UPDATE login_activity SET logout_time = CURRENT_TIMESTAMP WHERE user_id = ? AND logout_time IS NULL", 
                 (session['user_id'],))
        conn.commit()
        conn.close()
    
    session.clear()
    flash('Logged out successfully', 'success')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    role = session['role']
    if role == 'student':
        return redirect(url_for('student_dashboard'))
    elif role == 'teacher':
        return redirect(url_for('teacher_dashboard'))
    elif role == 'parent':
        return redirect(url_for('parent_dashboard'))
    return redirect(url_for('index'))

# Student Routes
@app.route('/student/dashboard')
@login_required
@role_required('student')
def student_dashboard():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get student details
    c.execute("SELECT * FROM students WHERE user_id = ?", (session['user_id'],))
    student = c.fetchone()
    
    if not student:
        flash('Student profile not found', 'error')
        return redirect(url_for('logout'))
    
    # Get column names
    c.execute("PRAGMA table_info(students)")
    columns = [col[1] for col in c.fetchall()]
    student_dict = dict(zip(columns, student))
    
    # Get recent quiz scores
    c.execute("SELECT * FROM quizzes WHERE student_id = ? ORDER BY quiz_date DESC LIMIT 5", 
              (student[0],))
    recent_quizzes = c.fetchall()
    
    # Get today's study schedule
    today = datetime.now().weekday()
    c.execute("SELECT * FROM study_schedule WHERE student_id = ? AND day_of_week = ? AND completed = 0",
              (student[0], today))
    today_schedule = c.fetchall()
    
    # Get risk history for trend
    c.execute("SELECT risk_score, recorded_date FROM risk_history WHERE student_id = ? ORDER BY recorded_date DESC LIMIT 7",
              (student[0],))
    risk_history = c.fetchall()
    
    conn.close()
    
    # Calculate risk score if not set or if it's 0
    if student_dict.get('risk_score') is None or student_dict.get('risk_score') == 0:
        calculate_risk_score(student[0])
        # Re-fetch student data after calculation
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        c.execute("SELECT * FROM students WHERE user_id = ?", (session['user_id'],))
        student = c.fetchone()
        conn.close()
    
    return render_template('student/dashboard.html', 
                         student=student,
                         recent_quizzes=recent_quizzes,
                         today_schedule=today_schedule,
                         risk_history=risk_history)

@app.route('/student/update_profile', methods=['GET', 'POST'])
@login_required
@role_required('student')
def update_profile():
    if request.method == 'POST':
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        # Update student profile
        c.execute('''UPDATE students SET 
                     age=?, gender=?, category=?, admission_type=?, hometown=?,
                     department=?, semester=?, attendance_percentage=?, cgpa=?,
                     internal_marks=?, backlogs=?, previous_academic_score=?,
                     family_income=?, parent_education=?, scholarship_status=?,
                     part_time_job=?, internet_access=?, study_hours_per_day=?,
                     extracurricular_participation=?, library_usage=?,
                     class_participation=?, counseling_sessions=?, stress_level=?,
                     motivation_level=?, peer_support=?, mental_health_support=?,
                     last_updated=CURRENT_TIMESTAMP
                     WHERE user_id=?''',
                  (request.form['age'], request.form['gender'], request.form['category'],
                   request.form['admission_type'], request.form['hometown'],
                   request.form['department'], request.form['semester'],
                   request.form['attendance_percentage'], request.form['cgpa'],
                   request.form['internal_marks'], request.form['backlogs'],
                   request.form['previous_academic_score'], request.form['family_income'],
                   request.form['parent_education'], request.form['scholarship_status'],
                   request.form['part_time_job'], request.form['internet_access'],
                   request.form['study_hours_per_day'], request.form['extracurricular_participation'],
                   request.form['library_usage'], request.form['class_participation'],
                   request.form['counseling_sessions'], request.form['stress_level'],
                   request.form['motivation_level'], request.form['peer_support'],
                   request.form['mental_health_support'], session['user_id']))
        
        conn.commit()
        
        # Get student id
        c.execute("SELECT id FROM students WHERE user_id = ?", (session['user_id'],))
        student_id = c.fetchone()[0]
        conn.close()
        
        # Calculate initial risk score
        calculate_risk_score(student_id)
        
        flash('Profile updated successfully!', 'success')
        return redirect(url_for('student_dashboard'))
    
    return render_template('student/update_profile.html')

@app.route('/student/quiz')
@login_required
@role_required('student')
def quiz():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get student's department and id
    c.execute("SELECT department, id FROM students WHERE user_id = ?", (session['user_id'],))
    result = c.fetchone()
    
    if not result:
        flash('Student profile not found', 'error')
        conn.close()
        return redirect(url_for('student_dashboard'))
    
    department = result[0] or 'General'
    student_id = result[1]
    
    # Check if there are any quiz questions in the database
    c.execute("SELECT COUNT(*) FROM quiz_questions")
    question_count = c.fetchone()[0]
    
    if question_count == 0:
        # Initialize quiz questions if none exist
        init_quiz_questions()
    
    # Generate personalized quiz with error handling
    try:
        questions = generate_daily_quiz(student_id)
    except Exception as e:
        print(f"Error generating quiz: {e}")
        questions = []
    
    conn.close()
    
    if not questions:
        flash('No quiz questions available. Please try again later.', 'warning')
        return redirect(url_for('student_dashboard'))
    
    return render_template('student/quiz.html', questions=questions, student_id=student_id)

@app.route('/student/submit_quiz', methods=['POST'])
@login_required
@role_required('student')
def submit_quiz():
    data = request.json
    student_id = data['student_id']
    answers = data['answers']
    
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    score = 0
    total = len(answers)
    
    for answer in answers:
        c.execute("SELECT correct_answer FROM quiz_questions WHERE id = ?", (answer['question_id'],))
        correct = c.fetchone()[0]
        if answer['selected'] == correct:
            score += 1
    
    percentage = (score / total) * 100
    
    # Save quiz result
    c.execute('''INSERT INTO quizzes (student_id, subject, score, total_questions, difficulty)
                 VALUES (?, ?, ?, ?, ?)''',
              (student_id, 'General', percentage, total, 'Mixed'))
    
    conn.commit()
    conn.close()
    
    # Recalculate risk score after quiz
    calculate_risk_score(student_id)
    
    return jsonify({'score': percentage, 'total': total})

@app.route('/student/study_schedule')
@login_required
@role_required('student')
def view_study_schedule():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    c.execute("SELECT id FROM students WHERE user_id = ?", (session['user_id'],))
    student_id = c.fetchone()[0]
    
    # Get weekly schedule
    c.execute('''SELECT * FROM study_schedule WHERE student_id = ? ORDER BY day_of_week, start_time''',
              (student_id,))
    schedule = c.fetchall()
    
    # Group by day
    weekly_schedule = {i: [] for i in range(7)}
    for item in schedule:
        weekly_schedule[item[2]].append(item)
    
    conn.close()
    
    return render_template('student/study_schedule.html', weekly_schedule=weekly_schedule)

@app.route('/student/complete_task/<int:task_id>', methods=['POST'])
@login_required
@role_required('student')
def complete_task(task_id):
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    c.execute("UPDATE study_schedule SET completed = 1 WHERE id = ?", (task_id,))
    conn.commit()
    conn.close()
    
    return jsonify({'success': True})

@app.route('/student/risk_analysis')
@login_required
@role_required('student')
def risk_analysis():
    conn = None
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        # Get student id
        c.execute("SELECT id FROM students WHERE user_id = ?", (session['user_id'],))
        result = c.fetchone()
        
        if not result:
            flash('Student profile not found', 'error')
            return redirect(url_for('student_dashboard'))
        
        student_id = result[0]
        
        # Get risk history
        c.execute('''SELECT risk_score, recorded_date FROM risk_history 
                     WHERE student_id = ? ORDER BY recorded_date''', (student_id,))
        risk_history = c.fetchall()
        
        # Get performance metrics
        c.execute('''SELECT AVG(score) as avg_score, COUNT(*) as quiz_count 
                     FROM quizzes WHERE student_id = ?''', (student_id,))
        quiz_stats = c.fetchone()
        
        # Get current student data
        c.execute("SELECT * FROM students WHERE id = ?", (student_id,))
        student = c.fetchone()
        
        if not student:
            flash('Student data not found', 'error')
            return redirect(url_for('student_dashboard'))
        
        # Get column names
        c.execute("PRAGMA table_info(students)")
        columns = [col[1] for col in c.fetchall()]
        
        # Convert to dictionary for easier access
        student_dict = {}
        if student:
            for i, col in enumerate(columns):
                student_dict[col] = student[i]
        
        # Get weak subjects (using the same connection)
        c.execute('''SELECT subject, AVG(score) as avg_score, COUNT(*) as attempts
                     FROM quizzes 
                     WHERE student_id = ? 
                     GROUP BY subject 
                     ORDER BY avg_score ASC''', (student_id,))
        weak_subjects = c.fetchall()
        
        # Get recent quizzes
        c.execute('''SELECT * FROM quizzes 
                     WHERE student_id = ? 
                     ORDER BY quiz_date DESC LIMIT 10''', (student_id,))
        recent_quizzes = c.fetchall()
        
        # Get risk escalations
        c.execute('''SELECT * FROM risk_escalations 
                     WHERE student_id = ? AND resolved = 0 
                     ORDER BY priority''', (student_id,))
        escalations = c.fetchall()
        
        # Close connection before calling other functions
        conn.close()
        conn = None
        
        # Now call other functions that might create their own connections
        pattern = get_student_learning_pattern(student_id)
        trends = analyze_performance_trend(student_id)
        alerts = monitor_student_behavior(student_id)
        rank_info = get_student_rank(student_id)
        risk_factors = analyze_risk_factors(student)
        
        return render_template('student/risk_analysis.html',
                             student=student,
                             student_dict=student_dict,
                             risk_history=risk_history,
                             quiz_stats=quiz_stats,
                             risk_factors=risk_factors,
                             pattern=pattern,
                             trends=trends,
                             alerts=alerts,
                             rank_info=rank_info,
                             weak_subjects=weak_subjects,
                             recent_quizzes=recent_quizzes,
                             escalations=escalations)
    
    except Exception as e:
        print(f"Error in risk_analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        flash(f'Error loading risk analysis: {str(e)}', 'error')
        return redirect(url_for('student_dashboard'))
    
    finally:
        if conn:
            conn.close()

# Teacher Routes
@app.route('/teacher/dashboard')
@login_required
@role_required('teacher')
def teacher_dashboard():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get all students with their risk levels
    c.execute('''SELECT s.*, u.email 
                 FROM students s 
                 JOIN users u ON s.user_id = u.id 
                 ORDER BY s.risk_score DESC''')
    
    students = c.fetchall()
    
    # Get column names
    c.execute("PRAGMA table_info(students)")
    columns = [col[1] for col in c.fetchall()]
    columns.append('email')
    
    # Get risk distribution
    risk_counts = {'Low': 0, 'Medium': 0, 'High': 0}
    
    for student in students:
        student_dict = dict(zip(columns, student))
        risk_level = student_dict.get('risk_level', 'Low')
        if risk_level in risk_counts:
            risk_counts[risk_level] += 1
    
    # Get recent meetings
    c.execute('''SELECT m.*, s.name as student_name 
                 FROM meetings m 
                 JOIN students s ON m.student_id = s.id 
                 WHERE m.teacher_id = (SELECT id FROM teachers WHERE user_id = ?)
                 ORDER BY m.meeting_date DESC LIMIT 5''', (session['user_id'],))
    meetings = c.fetchall()
    
    # Get anomaly detection results
    anomalies = detect_anomalies()
    
    # Get learning patterns
    patterns = analyze_learning_patterns()
    
    conn.close()
    
    return render_template('teacher/dashboard.html',
                         students=students,
                         risk_counts=risk_counts,
                         meetings=meetings,
                         anomalies=anomalies,
                         patterns=patterns)

@app.route('/teacher/student/<int:student_id>')
@login_required
@role_required('teacher')
def view_student(student_id):
    conn = None
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        # Get student details
        c.execute('''SELECT s.*, u.email 
                     FROM students s 
                     JOIN users u ON s.user_id = u.id 
                     WHERE s.id = ?''', (student_id,))
        student = c.fetchone()
        
        if not student:
            flash('Student not found', 'error')
            return redirect(url_for('teacher_dashboard'))
        
        # Get column names
        c.execute("PRAGMA table_info(students)")
        columns = [col[1] for col in c.fetchall()]
        columns.append('email')
        
        # Get quiz history
        c.execute('''SELECT * FROM quizzes WHERE student_id = ? ORDER BY quiz_date DESC''', (student_id,))
        quizzes = c.fetchall()
        
        # Get risk history
        c.execute('''SELECT risk_score, recorded_date FROM risk_history 
                     WHERE student_id = ? ORDER BY recorded_date''', (student_id,))
        risk_history = c.fetchall()
        
        # Get attendance
        c.execute('''SELECT * FROM attendance WHERE student_id = ? ORDER BY date DESC LIMIT 30''', 
                  (student_id,))
        attendance = c.fetchall()
        
        # Get learning pattern
        pattern = get_student_learning_pattern(student_id)
        
        # Get performance trends
        trends = analyze_performance_trend(student_id)
        
        # Get risk escalations
        c.execute('''SELECT * FROM risk_escalations 
                     WHERE student_id = ? AND resolved = 0 
                     ORDER BY priority''', (student_id,))
        escalations = c.fetchall()
        
        # Convert student tuple to dict for easier template access
        student_dict = {}
        if student:
            for i, col in enumerate(columns):
                student_dict[col] = student[i]
        
        return render_template('teacher/student_detail.html',
                             student=student_dict,  # Pass as dict instead of tuple
                             student_tuple=student,  # Keep original if needed
                             quizzes=quizzes,
                             risk_history=risk_history,
                             attendance=attendance,
                             pattern=pattern,
                             trends=trends,
                             escalations=escalations)
    except Exception as e:
        print(f"Error in view_student: {str(e)}")
        flash(f'Error loading student data: {str(e)}', 'error')
        return redirect(url_for('teacher_dashboard'))
    finally:
        if conn:
            conn.close()
            
@app.route('/teacher/add_student', methods=['GET', 'POST'])
@login_required
@role_required('teacher')
def add_student():
    if request.method == 'POST':
        conn = None
        try:
            # Create user account for student
            email = request.form['email']
            password = generate_password_hash('student123')
            name = request.form['name']
            
            conn = sqlite3.connect(app.config['DATABASE'])
            c = conn.cursor()
            
            c.execute("INSERT INTO users (email, password, role, name) VALUES (?, ?, ?, ?)",
                     (email, password, 'student', name))
            user_id = c.lastrowid
            
            # Get all form values with defaults
            student_data = {
                'user_id': user_id,
                'student_id': f"STU{user_id:04d}",
                'name': name,
                'department': request.form.get('department', 'Not specified'),
                'semester': request.form.get('semester', 1),
                'cgpa': float(request.form.get('cgpa', 7.0)),
                'attendance_percentage': float(request.form.get('attendance_percentage', 75.0)),
                'backlogs': int(request.form.get('backlogs', 0)),
                'study_hours_per_day': float(request.form.get('study_hours_per_day', 3.0)),
                'age': request.form.get('age'),
                'gender': request.form.get('gender'),
                'category': request.form.get('category'),
                'hometown': request.form.get('hometown'),
                'previous_academic_score': request.form.get('previous_academic_score'),
                'internal_marks': request.form.get('internal_marks'),
                'family_income': request.form.get('family_income'),
                'parent_education': request.form.get('parent_education'),
                'scholarship_status': request.form.get('scholarship_status', 'No'),
                'part_time_job': request.form.get('part_time_job', 'No'),
                'internet_access': request.form.get('internet_access', 'Yes'),
                'extracurricular_participation': request.form.get('extracurricular_participation', 'No'),
                'library_usage': request.form.get('library_usage', 'Occasional'),
                'class_participation': request.form.get('class_participation', 'Moderate'),
                'counseling_sessions': int(request.form.get('counseling_sessions', 0)),
                'stress_level': request.form.get('stress_level', 'Medium'),
                'motivation_level': request.form.get('motivation_level', 'Medium'),
                'peer_support': request.form.get('peer_support', 'Medium'),
                'mental_health_support': request.form.get('mental_health_support', 'No')
            }
            
            # Build the INSERT query dynamically
            columns = ', '.join(student_data.keys())
            placeholders = ', '.join(['?' for _ in student_data])
            
            query = f"INSERT INTO students ({columns}) VALUES ({placeholders})"
            c.execute(query, list(student_data.values()))
            
            student_record_id = c.lastrowid
            
            # Create parent account if requested
            if request.form.get('create_parent') == 'on':
                parent_email = request.form.get('parent_email')
                parent_name = request.form.get('parent_name')
                parent_phone = request.form.get('parent_phone')
                
                if parent_email and parent_name:
                    parent_password = generate_password_hash('parent123')
                    c.execute("INSERT INTO users (email, password, role, name) VALUES (?, ?, ?, ?)",
                             (parent_email, parent_password, 'parent', parent_name))
                    parent_user_id = c.lastrowid
                    
                    c.execute('''INSERT INTO parents (user_id, name, email, phone, student_id)
                                 VALUES (?, ?, ?, ?, ?)''',
                             (parent_user_id, parent_name, parent_email, parent_phone, student_record_id))
            
            conn.commit()
            
            # Calculate initial risk score
            calculate_risk_score(student_record_id)
            
            flash(f'Student added successfully! Default password: student123', 'success')
            
        except sqlite3.IntegrityError as e:
            flash(f'Error: Email already exists', 'error')
            if conn:
                conn.rollback()
        except ValueError as e:
            flash(f'Error: Invalid numeric value - {str(e)}', 'error')
            if conn:
                conn.rollback()
        except Exception as e:
            flash(f'Error: {str(e)}', 'error')
            if conn:
                conn.rollback()
        finally:
            if conn:
                conn.close()
        
        return redirect(url_for('teacher_dashboard'))
    
    return render_template('teacher/add_student.html')

@app.route('/teacher/fix_all_students')
@login_required
@role_required('teacher')
def fix_all_students():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Update all students with NULL values to use defaults
    c.execute('''UPDATE students SET 
                 cgpa = COALESCE(cgpa, 7.0),
                 attendance_percentage = COALESCE(attendance_percentage, 75.0),
                 backlogs = COALESCE(backlogs, 0),
                 study_hours_per_day = COALESCE(study_hours_per_day, 3.0),
                 department = COALESCE(department, 'Not specified'),
                 semester = COALESCE(semester, 1),
                 scholarship_status = COALESCE(scholarship_status, 'No'),
                 part_time_job = COALESCE(part_time_job, 'No'),
                 internet_access = COALESCE(internet_access, 'Yes'),
                 library_usage = COALESCE(library_usage, 'Occasional'),
                 class_participation = COALESCE(class_participation, 'Moderate'),
                 counseling_sessions = COALESCE(counseling_sessions, 0),
                 stress_level = COALESCE(stress_level, 'Medium'),
                 motivation_level = COALESCE(motivation_level, 'Medium'),
                 peer_support = COALESCE(peer_support, 'Medium'),
                 mental_health_support = COALESCE(mental_health_support, 'No')''')
    
    updated_count = c.rowcount
    conn.commit()
    
    # Recalculate risk scores
    c.execute("SELECT id FROM students")
    students = c.fetchall()
    for student in students:
        calculate_risk_score(student[0])
    
    conn.close()
    
    flash(f'Fixed {updated_count} students with NULL values', 'success')
    return redirect(url_for('teacher_dashboard'))

@app.route('/admin/initialize_models')
@login_required
@role_required('teacher')
def initialize_models():
    """Initialize and train ML models"""
    try:
        # Train ML models
        results = train_ml_models()
        
        if results:
            flash(f'Models trained successfully! Accuracy: LR={results["logistic_regression"]:.2f}, DT={results["decision_tree"]:.2f}, RF={results["random_forest"]:.2f}, XGB={results["xgboost"]:.2f}', 'success')
        else:
            flash('Not enough data to train models. Please add more students first.', 'warning')
    except Exception as e:
        flash(f'Error initializing models: {str(e)}', 'error')
    
    return redirect(url_for('teacher_dashboard'))

@app.route('/teacher/fix_existing_students')
@login_required
@role_required('teacher')
def fix_existing_students():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Update all students with NULL values to use defaults
    c.execute('''UPDATE students SET 
                 attendance_percentage = COALESCE(attendance_percentage, 75.0),
                 cgpa = COALESCE(cgpa, 7.0),
                 backlogs = COALESCE(backlogs, 0),
                 study_hours_per_day = COALESCE(study_hours_per_day, 3.0),
                 scholarship_status = COALESCE(scholarship_status, 'No'),
                 part_time_job = COALESCE(part_time_job, 'No'),
                 internet_access = COALESCE(internet_access, 'Yes'),
                 extracurricular_participation = COALESCE(extracurricular_participation, 'No'),
                 library_usage = COALESCE(library_usage, 'Occasional'),
                 class_participation = COALESCE(class_participation, 'Moderate'),
                 counseling_sessions = COALESCE(counseling_sessions, 0),
                 stress_level = COALESCE(stress_level, 'Medium'),
                 motivation_level = COALESCE(motivation_level, 'Medium'),
                 peer_support = COALESCE(peer_support, 'Medium'),
                 mental_health_support = COALESCE(mental_health_support, 'No')
                 WHERE attendance_percentage IS NULL 
                 OR cgpa IS NULL''')
    
    updated_count = c.rowcount
    conn.commit()
    
    # Recalculate risk scores for all students
    c.execute("SELECT id FROM students")
    students = c.fetchall()
    for student in students:
        calculate_risk_score(student[0])
    
    conn.close()
    
    flash(f'Fixed {updated_count} students with NULL values and recalculated risk scores', 'success')
    return redirect(url_for('teacher_dashboard'))

@app.route('/teacher/schedule_meeting', methods=['POST'])
@login_required
@role_required('teacher')
def schedule_meeting():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get teacher id
    c.execute("SELECT id FROM teachers WHERE user_id = ?", (session['user_id'],))
    teacher = c.fetchone()
    
    if not teacher:
        flash('Teacher profile not found', 'error')
        conn.close()
        return redirect(url_for('teacher_dashboard'))
    
    teacher_id = teacher[0]
    student_id = request.form['student_id']
    meeting_date = request.form['meeting_date']
    meeting_time = request.form['meeting_time']
    agenda = request.form['agenda']
    meeting_type = request.form.get('meeting_type', 'Academic Review')
    
    c.execute('''INSERT INTO meetings (teacher_id, student_id, meeting_date, meeting_time, agenda, meeting_type, status)
                 VALUES (?, ?, ?, ?, ?, ?, ?)''',
              (teacher_id, student_id, meeting_date, meeting_time, agenda, meeting_type, 'Scheduled'))
    
    conn.commit()
    conn.close()
    
    flash('Meeting scheduled successfully!', 'success')
    return redirect(url_for('teacher_dashboard'))

@app.route('/teacher/download_report/<int:student_id>')
@login_required
@role_required('teacher')
def download_report(student_id):
    # Generate natural language report
    report_text = generate_parent_report(student_id)
    
    if not report_text:
        flash('Error generating report', 'error')
        return redirect(url_for('teacher_dashboard'))
    
    # Create response with report
    response = app.response_class(
        response=report_text,
        status=200,
        mimetype='text/plain'
    )
    response.headers["Content-Disposition"] = f"attachment; filename=student_{student_id}_report.txt"
    
    return response

@app.route('/teacher/generate_report')
@login_required
@role_required('teacher')
def generate_report():
    report_type = request.args.get('type', 'summary')
    
    if report_type == 'summary':
        # Generate summary report for all students
        scoreboard = generate_scoreboard()
        
        # Create CSV
        import csv
        from io import StringIO
        
        si = StringIO()
        cw = csv.writer(si)
        cw.writerow(['Rank', 'Student ID', 'Name', 'Department', 'Semester', 'CGPA', 'Attendance', 'Quiz Avg', 'Composite Score'])
        
        for student in scoreboard:
            cw.writerow([
                student['rank'],
                student['student_id'],
                student['name'],
                student['department'],
                student['semester'],
                f"{student['cgpa']:.2f}" if student['cgpa'] else 'N/A',
                f"{student['attendance']:.1f}%" if student['attendance'] else 'N/A',
                f"{student['quiz_avg']:.1f}%" if student['quiz_avg'] else 'N/A',
                f"{student['composite_score']:.1f}"
            ])
        
        output = si.getvalue()
        
        response = app.response_class(
            response=output,
            status=200,
            mimetype='text/csv'
        )
        response.headers["Content-Disposition"] = "attachment; filename=student_scoreboard.csv"
        
        return response
    
    flash('Report generation feature coming soon!', 'info')
    return redirect(url_for('teacher_dashboard'))

@app.route('/parent/dashboard')
@login_required
@role_required('parent')
def parent_dashboard():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get parent details and linked student
    c.execute('''SELECT p.*, s.id as student_id, s.name as student_name, 
                 s.attendance_percentage, s.cgpa, s.risk_score, s.risk_level,
                 s.semester, s.department, s.student_id as student_id_code,
                 s.study_hours_per_day, s.backlogs, u.email as student_email
                 FROM parents p
                 LEFT JOIN students s ON p.student_id = s.id
                 LEFT JOIN users u ON s.user_id = u.id
                 WHERE p.user_id = ?''', (session['user_id'],))
    parent = c.fetchone()
    
    # Get column names for parent
    c.execute("PRAGMA table_info(parents)")
    parent_columns = [col[1] for col in c.fetchall()]
    parent_columns.extend(['student_id', 'student_name', 'attendance_percentage', 'cgpa', 
                          'risk_score', 'risk_level', 'semester', 'department', 
                          'student_id_code', 'study_hours_per_day', 'backlogs', 'student_email'])
    
    parent_dict = dict(zip(parent_columns, parent)) if parent else {}
    
    student_data = None
    recent_quizzes = []
    risk_history = []
    meetings = []
    last_report_date = None  # Initialize with default value
    
    if parent_dict and parent_dict.get('student_id'):  # if student_id exists
        student_id = parent_dict['student_id']
        
        # Get recent quizzes
        c.execute('''SELECT * FROM quizzes WHERE student_id = ? 
                     ORDER BY quiz_date DESC LIMIT 5''', (student_id,))
        recent_quizzes = c.fetchall()
        
        # Get risk history
        c.execute('''SELECT risk_score, recorded_date FROM risk_history 
                     WHERE student_id = ? ORDER BY recorded_date DESC LIMIT 7''', (student_id,))
        risk_history = c.fetchall()
        
        # Get recent meetings
        c.execute('''SELECT m.*, t.name as teacher_name
                     FROM meetings m
                     JOIN teachers t ON m.teacher_id = t.id
                     WHERE m.student_id = ?
                     ORDER BY m.meeting_date DESC LIMIT 5''', (student_id,))
        meetings = c.fetchall()
        
        # Get last report date
        c.execute('''SELECT escalated_at FROM risk_escalations 
                     WHERE student_id = ? AND rule_name LIKE '%Report%' 
                     ORDER BY escalated_at DESC LIMIT 1''', (student_id,))
        last_report_result = c.fetchone()
        last_report_date = last_report_result[0] if last_report_result else None
        
        # Build student data dictionary
        student_data = {
            'id': student_id,
            'student_id': parent_dict.get('student_id_code', 'N/A'),
            'name': parent_dict.get('student_name', 'Unknown'),
            'attendance': parent_dict.get('attendance_percentage', 0),
            'cgpa': parent_dict.get('cgpa', 0),
            'risk_score': parent_dict.get('risk_score', 0),
            'risk_level': parent_dict.get('risk_level', 'Low'),
            'semester': parent_dict.get('semester', 1),
            'department': parent_dict.get('department', 'Not specified'),
            'study_hours': parent_dict.get('study_hours_per_day', 0),
            'backlogs': parent_dict.get('backlogs', 0),
            'email': parent_dict.get('student_email', ''),
            'stress_level': 'Medium'  # This would come from student table if available
        }
    
    conn.close()
    
    return render_template('parent/dashboard.html',
                         parent=parent_dict,
                         student=student_data,
                         recent_quizzes=recent_quizzes,
                         risk_history=risk_history,
                         meetings=meetings,
                         last_report_date=last_report_date)

@app.route('/parent/link_student', methods=['POST'])
@login_required
@role_required('parent')
def link_student():
    student_id_code = request.form['student_id']
    
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Verify student exists
    c.execute("SELECT id, name FROM students WHERE student_id = ?", (student_id_code,))
    student = c.fetchone()
    
    if student:
        # Check if student is already linked to another parent
        c.execute("SELECT id FROM parents WHERE student_id = ?", (student[0],))
        existing_link = c.fetchone()
        
        if existing_link:
            flash('This student is already linked to another parent account', 'warning')
        else:
            c.execute("UPDATE parents SET student_id = ? WHERE user_id = ?", 
                     (student[0], session['user_id']))
            conn.commit()
            flash(f'Successfully linked to student: {student[1]}', 'success')
    else:
        flash(f'Invalid Student ID: {student_id_code}. Please check and try again.', 'error')
    
    conn.close()
    return redirect(url_for('parent_dashboard'))

@app.route('/parent/unlink_student')
@login_required
@role_required('parent')
def unlink_student():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    c.execute("UPDATE parents SET student_id = NULL WHERE user_id = ?", (session['user_id'],))
    conn.commit()
    conn.close()
    
    flash('Student unlinked successfully', 'success')
    return redirect(url_for('parent_dashboard'))

@app.route('/parent/request_report', methods=['POST'])
@login_required
@role_required('parent')
def request_report():
    """Request a custom report for the linked student"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get parent and student info
    c.execute('''SELECT p.*, s.id as student_id, s.name as student_name, u.email 
                 FROM parents p
                 JOIN students s ON p.student_id = s.id
                 JOIN users u ON s.user_id = u.id
                 WHERE p.user_id = ?''', (session['user_id'],))
    data = c.fetchone()
    conn.close()
    
    if data:
        # Generate report
        report_text = generate_parent_report(data[3])
        
        # In production, you'd email this report
        # For now, just return success
        return jsonify({'success': True, 'message': 'Report requested successfully'})
    
    return jsonify({'success': False, 'message': 'No student linked'})

# API Routes
@app.route('/api/students/list')
@login_required
@role_required('teacher')
def api_students_list():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    c.execute("SELECT id, student_id, name FROM students ORDER BY name")
    students = [{'id': row[0], 'student_id': row[1], 'name': row[2]} for row in c.fetchall()]
    conn.close()
    return jsonify(students)

# AI/ML Functions
def train_ml_models():
    """Train all ML models on historical student data"""
    conn = sqlite3.connect(app.config['DATABASE'])
    
    # Get training data from students and risk_history
    query = '''
        SELECT s.attendance_percentage, s.cgpa, s.backlogs, s.study_hours_per_day,
               s.previous_academic_score, s.counseling_sessions,
               AVG(q.score) as quiz_avg,
               CASE 
                   WHEN s.risk_level = 'Low' THEN 0
                   WHEN s.risk_level = 'Medium' THEN 1
                   ELSE 2
               END as risk_label
        FROM students s
        LEFT JOIN quizzes q ON s.id = q.student_id
        GROUP BY s.id
        HAVING s.attendance_percentage IS NOT NULL
    '''
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    if len(df) < 5:  # Need at least 5 samples
        print(f"Not enough data to train models. Only {len(df)} samples found.")
        return None
    
    # Prepare features
    feature_cols = ['attendance_percentage', 'cgpa', 'backlogs', 'study_hours_per_day',
                   'previous_academic_score', 'counseling_sessions', 'quiz_avg']
    
    X = df[feature_cols].fillna(0)
    y = df['risk_label']
    
    # Scale features
    global scaler
    X_scaled = scaler.fit_transform(X)  # FIT the scaler here!
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    results = {}
    
    # 1. Logistic Regression
    try:
        ml_models['logistic_regression'] = LogisticRegression(max_iter=1000, random_state=42)
        ml_models['logistic_regression'].fit(X_train, y_train)
        results['logistic_regression'] = ml_models['logistic_regression'].score(X_test, y_test)
        print(f"Logistic Regression Accuracy: {results['logistic_regression']:.2f}")
    except Exception as e:
        print(f"Error training Logistic Regression: {e}")
    
    # 2. Decision Tree
    try:
        ml_models['decision_tree'] = DecisionTreeClassifier(max_depth=5, random_state=42)
        ml_models['decision_tree'].fit(X_train, y_train)
        results['decision_tree'] = ml_models['decision_tree'].score(X_test, y_test)
        print(f"Decision Tree Accuracy: {results['decision_tree']:.2f}")
    except Exception as e:
        print(f"Error training Decision Tree: {e}")
    
    # 3. Random Forest
    try:
        ml_models['random_forest'] = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        ml_models['random_forest'].fit(X_train, y_train)
        results['random_forest'] = ml_models['random_forest'].score(X_test, y_test)
        print(f"Random Forest Accuracy: {results['random_forest']:.2f}")
    except Exception as e:
        print(f"Error training Random Forest: {e}")
    
    # 4. XGBoost
    try:
        ml_models['xgboost'] = xgb.XGBClassifier(n_estimators=100, max_depth=5, random_state=42)
        ml_models['xgboost'].fit(X_train, y_train)
        results['xgboost'] = ml_models['xgboost'].score(X_test, y_test)
        print(f"XGBoost Accuracy: {results['xgboost']:.2f}")
    except Exception as e:
        print(f"Error training XGBoost: {e}")
    
    # Save models
    try:
        joblib.dump(ml_models, 'ml_models.pkl')
        joblib.dump(scaler, 'scaler.pkl')
        print("Models saved successfully")
    except Exception as e:
        print(f"Error saving models: {e}")
    
    return results

def predict_with_ml_models(features):
    """Predict risk using ensemble of ML models"""
    # Load models if not in memory
    global ml_models, scaler
    
    # Check if scaler is fitted
    try:
        # Try to transform a dummy value to check if scaler is fitted
        dummy = np.array([[1,1,1,1,1,1,1]])
        scaler.transform(dummy)
    except:
        # Scaler not fitted, load from file or return default
        try:
            scaler = joblib.load('scaler.pkl')
            ml_models = joblib.load('ml_models.pkl')
        except:
            # If no models exist, return rule-based score
            print("ML models not available, using rule-based scoring")
            return calculate_weighted_risk(features)
    
    # Prepare feature vector
    feature_vector = np.array([[
        features['attendance'],
        features['cgpa'],
        features['backlogs'],
        features['study_hours'],
        features['previous_score'],
        features['counseling'],
        features['quiz_avg']
    ]])
    
    try:
        # Scale features
        feature_scaled = scaler.transform(feature_vector)
        
        # Get predictions from all models
        predictions = []
        probabilities = []
        
        if ml_models.get('logistic_regression'):
            pred = ml_models['logistic_regression'].predict(feature_scaled)[0]
            prob = ml_models['logistic_regression'].predict_proba(feature_scaled)[0]
            predictions.append(pred)
            probabilities.append(prob)
        
        if ml_models.get('decision_tree'):
            pred = ml_models['decision_tree'].predict(feature_scaled)[0]
            prob = ml_models['decision_tree'].predict_proba(feature_scaled)[0]
            predictions.append(pred)
            probabilities.append(prob)
        
        if ml_models.get('random_forest'):
            pred = ml_models['random_forest'].predict(feature_scaled)[0]
            prob = ml_models['random_forest'].predict_proba(feature_scaled)[0]
            predictions.append(pred)
            probabilities.append(prob)
        
        if ml_models.get('xgboost'):
            pred = ml_models['xgboost'].predict(feature_scaled)[0]
            prob = ml_models['xgboost'].predict_proba(feature_scaled)[0]
            predictions.append(pred)
            probabilities.append(prob)
        
        if predictions:
            # Ensemble prediction (majority voting)
            final_prediction = Counter(predictions).most_common(1)[0][0]
            
            # Average probability for risk score
            avg_probability = np.mean([p[final_prediction] for p in probabilities])
            
            # Convert to risk score (0-100)
            risk_score = (final_prediction * 33.33) + (avg_probability * 33.33)
            return risk_score
        else:
            return calculate_weighted_risk(features)
            
    except Exception as e:
        print(f"Error in ML prediction: {e}")
        return calculate_weighted_risk(features)
        
def calculate_risk_score(student_id):
    """Calculate risk score using multiple ML algorithms"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get student data
    c.execute("SELECT * FROM students WHERE id = ?", (student_id,))
    student = c.fetchone()
    
    if not student:
        conn.close()
        return
    
    # Get column names
    c.execute("PRAGMA table_info(students)")
    columns = [col[1] for col in c.fetchall()]
    
    # Get quiz performance
    c.execute("SELECT AVG(score) as avg_score, COUNT(*) as quiz_count FROM quizzes WHERE student_id = ?",
              (student_id,))
    quiz_stats = c.fetchone()
    
    # Create feature dictionary with proper type conversion
    student_dict = dict(zip(columns, student))
    
    # Safely convert values to float, handling None and empty strings
    def safe_float_conversion(value, default=0.0):
        if value is None or value == '':
            return default
        try:
            return float(value)
        except (ValueError, TypeError):
            return default
    
    def safe_int_conversion(value, default=0):
        if value is None or value == '':
            return default
        try:
            return int(value)
        except (ValueError, TypeError):
            return default
    
    # Extract features with safe conversion
    features = {
        'attendance': safe_float_conversion(student_dict.get('attendance_percentage'), 75.0),
        'cgpa': safe_float_conversion(student_dict.get('cgpa'), 7.0),
        'backlogs': safe_int_conversion(student_dict.get('backlogs'), 0),
        'study_hours': safe_float_conversion(student_dict.get('study_hours_per_day'), 3.0),
        'previous_score': safe_float_conversion(student_dict.get('previous_academic_score'), 70.0),
        'counseling': safe_int_conversion(student_dict.get('counseling_sessions'), 0),
        'quiz_avg': safe_float_conversion(quiz_stats[0] if quiz_stats and quiz_stats[0] else 70.0, 70.0),
        'quiz_count': safe_int_conversion(quiz_stats[1] if quiz_stats and quiz_stats[1] else 0, 0)
    }
    
    # Calculate risk using multiple algorithms
    weighted_score = calculate_weighted_risk(features)
    rule_based_risk = rule_based_classification(features)
    ml_risk = predict_with_ml_models(features)
    
    # Combine scores (weighted average)
    final_risk_score = (weighted_score * 0.4 + rule_based_risk * 0.3 + ml_risk * 0.3)
    final_risk_score = min(100, max(0, final_risk_score))  # Clamp between 0 and 100
    
    # Determine risk level
    if final_risk_score < 30:
        risk_level = 'Low'
    elif final_risk_score < 60:
        risk_level = 'Medium'
    else:
        risk_level = 'High'
    
    # Update student record
    c.execute('''UPDATE students SET risk_score = ?, risk_level = ?, last_updated = CURRENT_TIMESTAMP
                 WHERE id = ?''', (final_risk_score, risk_level, student_id))
    
    # Save to risk history
    c.execute('''INSERT INTO risk_history (student_id, risk_score, risk_level)
                 VALUES (?, ?, ?)''', (student_id, final_risk_score, risk_level))
    
    conn.commit()
    
    # Check if risk increased significantly
    check_risk_escalation(student_id, final_risk_score, risk_level)
    
    # Generate personalized study schedule if needed
    if risk_level in ['Medium', 'High']:
        generate_study_plan_kmeans(student_id, features)
    
    conn.close()
    print(f"Student {student_id}: Risk Score = {final_risk_score:.2f}, Level = {risk_level}")
    
    return final_risk_score

def calculate_weighted_risk(features):
    """Weighted scoring algorithm for risk calculation"""
    weights = {
        'attendance': 0.20,
        'cgpa': 0.25,
        'backlogs': 0.15,
        'study_hours': 0.10,
        'previous_score': 0.10,
        'counseling': 0.10,
        'quiz_avg': 0.10
    }
    
    score = 0
    
    # Attendance (lower attendance = higher risk)
    attendance_risk = max(0, 100 - features['attendance'])
    score += attendance_risk * weights['attendance']
    
    # CGPA (lower CGPA = higher risk)
    cgpa_risk = max(0, (10 - features['cgpa']) * 10)
    score += cgpa_risk * weights['cgpa']
    
    # Backlogs (more backlogs = higher risk)
    backlog_risk = min(100, features['backlogs'] * 20)
    score += backlog_risk * weights['backlogs']
    
    # Study hours (fewer hours = higher risk)
    study_risk = max(0, (8 - features['study_hours']) * 12.5)
    score += study_risk * weights['study_hours']
    
    # Previous score (lower = higher risk)
    prev_risk = max(0, 100 - features['previous_score'])
    score += prev_risk * weights['previous_score']
    
    # Counseling sessions (more sessions might indicate issues)
    counseling_risk = min(50, features['counseling'] * 10)
    score += counseling_risk * weights['counseling']
    
    # Quiz average (lower = higher risk)
    quiz_risk = max(0, 100 - features['quiz_avg'])
    score += quiz_risk * weights['quiz_avg']
    
    return score

def rule_based_classification(features):
    """Rule-based threshold classification"""
    risk_score = 0
    
    # Rule 1: Attendance below 75%
    if features['attendance'] < 75:
        risk_score += 30
    elif features['attendance'] < 85:
        risk_score += 15
    
    # Rule 2: CGPA below 6.0
    if features['cgpa'] < 6.0:
        risk_score += 35
    elif features['cgpa'] < 7.5:
        risk_score += 20
    
    # Rule 3: Multiple backlogs
    if features['backlogs'] >= 3:
        risk_score += 40
    elif features['backlogs'] >= 1:
        risk_score += 20
    
    # Rule 4: Low study hours
    if features['study_hours'] < 2:
        risk_score += 25
    elif features['study_hours'] < 4:
        risk_score += 10
    
    # Rule 5: Poor quiz performance
    if features['quiz_avg'] < 40:
        risk_score += 30
    elif features['quiz_avg'] < 60:
        risk_score += 15
    
    return min(100, risk_score)

@app.route('/admin/cleanup_student_data')
@login_required
@role_required('teacher')
def cleanup_student_data():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get all students
    c.execute("SELECT id, name FROM students")
    students = c.fetchall()
    
    updates = 0
    for student_id, name in students:
        # Check if student has minimal data
        c.execute('''SELECT department, semester, attendance_percentage, cgpa 
                     FROM students WHERE id = ?''', (student_id,))
        data = c.fetchone()
        
        if not data[0] or not data[1] or not data[2] or not data[3]:
            # Update with defaults
            c.execute('''UPDATE students SET 
                         department = COALESCE(department, 'Not specified'),
                         semester = COALESCE(semester, 1),
                         attendance_percentage = COALESCE(attendance_percentage, 75.0),
                         cgpa = COALESCE(cgpa, 7.0),
                         backlogs = COALESCE(backlogs, 0)
                         WHERE id = ?''', (student_id,))
            updates += 1
    
    conn.commit()
    conn.close()
    
    # Recalculate all risk scores
    recalculate_all_risk()
    
    flash(f'Cleaned up {updates} student records', 'success')
    return redirect(url_for('teacher_dashboard'))
    
@app.route('/admin/fix_null_values')
@login_required
@role_required('teacher')
def fix_null_values():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Update NULL values with defaults
    updates = []
    
    # Fix department
    c.execute("UPDATE students SET department = 'Not specified' WHERE department IS NULL OR department = ''")
    updates.append(('department', c.rowcount))
    
    # Fix semester
    c.execute("UPDATE students SET semester = 1 WHERE semester IS NULL")
    updates.append(('semester', c.rowcount))
    
    # Fix CGPA
    c.execute("UPDATE students SET cgpa = 7.0 WHERE cgpa IS NULL")
    updates.append(('cgpa', c.rowcount))
    
    # Fix attendance
    c.execute("UPDATE students SET attendance_percentage = 75.0 WHERE attendance_percentage IS NULL")
    updates.append(('attendance', c.rowcount))
    
    # Fix backlogs
    c.execute("UPDATE students SET backlogs = 0 WHERE backlogs IS NULL")
    updates.append(('backlogs', c.rowcount))
    
    # Fix study hours
    c.execute("UPDATE students SET study_hours_per_day = 3.0 WHERE study_hours_per_day IS NULL")
    updates.append(('study_hours', c.rowcount))
    
    conn.commit()
    
    # Recalculate risk scores
    c.execute("SELECT id FROM students")
    students = c.fetchall()
    for student in students:
        calculate_risk_score(student[0])
    
    conn.close()
    
    result = "<br>".join([f"Updated {count} records for {field}" for field, count in updates])
    flash(f'Fixed NULL values:<br>{result}', 'success')
    return redirect(url_for('teacher_dashboard'))

# FIXED: generate_daily_quiz function with proper None handling
def generate_daily_quiz(student_id):
    """Generate personalized daily quiz based on student's weak areas"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # First, check if there are any quiz questions
    c.execute("SELECT COUNT(*) FROM quiz_questions")
    total_questions = c.fetchone()[0]
    
    if total_questions == 0:
        print("No quiz questions found in database")
        conn.close()
        return []
    
    # Get student's weak subjects from quiz history with safe handling
    c.execute('''SELECT subject, AVG(score) as avg_score 
                 FROM quizzes 
                 WHERE student_id = ? 
                 GROUP BY subject 
                 ORDER BY avg_score ASC''', (student_id,))
    weak_subjects = c.fetchall()
    
    # Get student's current semester and department
    c.execute("SELECT department, semester FROM students WHERE id = ?", (student_id,))
    student_info = c.fetchone()
    
    # SAFE HANDLING: Check if student_info exists and has values
    department = None
    semester = 1
    if student_info:
        department = student_info[0] if student_info[0] else None
        semester = student_info[1] if student_info[1] is not None else 1
    
    # Prepare quiz questions
    quiz_questions = []
    question_ids = set()  # To avoid duplicate questions
    
    # Determine difficulty based on semester with safe integer conversion
    semester_int = 1
    try:
        semester_int = int(semester) if semester is not None else 1
    except (ValueError, TypeError):
        semester_int = 1
    
    if semester_int <= 2:
        difficulties = ['Easy', 'Easy', 'Medium']
    elif semester_int <= 4:
        difficulties = ['Easy', 'Medium', 'Hard']
    else:
        difficulties = ['Medium', 'Hard', 'Hard']
    
    # If student has weak subjects, focus on them
    if weak_subjects and len(weak_subjects) > 0:
        for subject_data in weak_subjects[:3]:
            subject = subject_data[0]
            avg_score = subject_data[1]
            
            # SAFE HANDLING: Check if avg_score is None
            if avg_score is None:
                avg_score = 50  # Default to medium difficulty
            
            # Determine difficulty based on performance
            try:
                avg_score_float = float(avg_score)
                if avg_score_float < 40:
                    sub_difficulties = ['Easy', 'Easy', 'Medium']
                elif avg_score_float < 60:
                    sub_difficulties = ['Easy', 'Medium', 'Medium']
                else:
                    sub_difficulties = ['Medium', 'Hard', 'Hard']
            except (ValueError, TypeError):
                sub_difficulties = ['Easy', 'Medium', 'Hard']
            
            for diff in sub_difficulties:
                if len(quiz_questions) >= 10:
                    break
                    
                try:
                    c.execute('''SELECT * FROM quiz_questions 
                                 WHERE subject LIKE ? AND difficulty = ?
                                 ORDER BY RANDOM() LIMIT 1''', 
                             (f'%{subject}%', diff))
                    question = c.fetchone()
                except Exception as e:
                    print(f"Error fetching question: {e}")
                    continue
                
                if question and question[0] not in question_ids:
                    quiz_questions.append(question)
                    question_ids.add(question[0])
    
    # If not enough questions, add department-specific questions
    if len(quiz_questions) < 10 and department:
        remaining = 10 - len(quiz_questions)
        for diff in difficulties:
            if remaining <= 0:
                break
                
            try:
                c.execute('''SELECT * FROM quiz_questions 
                             WHERE subject LIKE ? AND difficulty = ?
                             ORDER BY RANDOM() LIMIT ?''', 
                         (f'%{department}%', diff, remaining))
                questions = c.fetchall()
            except Exception as e:
                print(f"Error fetching department questions: {e}")
                continue
            
            for q in questions:
                if q[0] not in question_ids and len(quiz_questions) < 10:
                    quiz_questions.append(q)
                    question_ids.add(q[0])
                    remaining -= 1
    
    # If still not enough, add general questions
    if len(quiz_questions) < 10:
        remaining = 10 - len(quiz_questions)
        try:
            c.execute('''SELECT * FROM quiz_questions 
                         WHERE subject = 'General'
                         ORDER BY RANDOM() LIMIT ?''', (remaining,))
            questions = c.fetchall()
        except Exception as e:
            print(f"Error fetching general questions: {e}")
            questions = []
        
        for q in questions:
            if q[0] not in question_ids and len(quiz_questions) < 10:
                quiz_questions.append(q)
                question_ids.add(q[0])
    
    # If still not enough, get any questions
    if len(quiz_questions) < 10:
        remaining = 10 - len(quiz_questions)
        try:
            c.execute('''SELECT * FROM quiz_questions 
                         ORDER BY RANDOM() LIMIT ?''', (remaining,))
            questions = c.fetchall()
        except Exception as e:
            print(f"Error fetching random questions: {e}")
            questions = []
        
        for q in questions:
            if q[0] not in question_ids and len(quiz_questions) < 10:
                quiz_questions.append(q)
                question_ids.add(q[0])
    
    conn.close()
    
    # Shuffle questions
    if quiz_questions:
        random.shuffle(quiz_questions)
    
    print(f"Generated {len(quiz_questions)} quiz questions for student {student_id}")
    return quiz_questions[:10]  # Return exactly 10 questions

def generate_study_plan_kmeans(student_id, features):
    """Generate study plan using K-Means clustering"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get all students' study patterns
    c.execute('''SELECT id, study_hours_per_day, attendance_percentage, cgpa, backlogs
                 FROM students WHERE study_hours_per_day IS NOT NULL''')
    all_students = c.fetchall()
    
    if len(all_students) < 5:
        # Fall back to rule-based if not enough data
        return generate_study_schedule(student_id, features)
    
    # Prepare data for clustering with safe None handling
    X = []
    for s in all_students:
        study_hours = s[1] if s[1] is not None else 3
        attendance = s[2] if s[2] is not None else 75
        cgpa = s[3] if s[3] is not None else 7
        backlogs = s[4] if s[4] is not None else 0
        X.append([study_hours, attendance, cgpa, backlogs])
    
    X = np.array(X)
    
    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X)
    
    # Find which cluster the current student belongs to
    current_features = np.array([[
        features['study_hours'],
        features['attendance'],
        features['cgpa'],
        features['backlogs']
    ]])
    student_cluster = kmeans.predict(current_features)[0]
    
    # Get successful students from same cluster (high CGPA)
    cluster_indices = np.where(clusters == student_cluster)[0]
    cluster_students = [all_students[i] for i in cluster_indices]
    
    # Filter high-performers (CGPA > 8)
    high_performers = []
    for s in cluster_students:
        cgpa = s[3] if s[3] is not None else 0
        if cgpa > 8:
            high_performers.append(s)
    
    if high_performers:
        # Average study hours of high performers
        study_hours_list = [s[1] if s[1] is not None else 3 for s in high_performers]
        avg_study_hours = np.mean(study_hours_list)
        # Recommend slightly more than current
        recommended_hours = min(8, max(features['study_hours'], avg_study_hours))
    else:
        recommended_hours = min(8, features['study_hours'] + 1)
    
    conn.close()
    
    # Generate schedule with recommended hours
    return generate_custom_study_schedule(student_id, recommended_hours, features)

def generate_custom_study_schedule(student_id, study_hours, features):
    """Generate study schedule with custom hours"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Clear existing schedule
    c.execute("DELETE FROM study_schedule WHERE student_id = ?", (student_id,))
    
    # Get weak subjects with safe handling
    c.execute('''SELECT subject, AVG(score) as avg_score 
                 FROM quizzes 
                 WHERE student_id = ? 
                 GROUP BY subject 
                 ORDER BY avg_score ASC 
                 LIMIT 3''', (student_id,))
    weak_subjects = c.fetchall()
    
    subjects = []
    for s in weak_subjects:
        subject = s[0] if s[0] else 'General'
        subjects.append(subject)
    
    if not subjects:
        subjects = ['Mathematics', 'Programming', 'Theory']
    
    # Distribute study hours across week
    days_per_week = 6  # Study 6 days a week
    daily_hours = study_hours
    
    for day in range(days_per_week):
        hours_per_subject = daily_hours / len(subjects)
        
        for i, subject in enumerate(subjects):
            start_hour = 9 + (i * 2)
            end_hour = start_hour + int(hours_per_subject)
            
            c.execute('''INSERT INTO study_schedule 
                         (student_id, day_of_week, subject, start_time, end_time, topic)
                         VALUES (?, ?, ?, ?, ?, ?)''',
                      (student_id, day, subject, 
                       f"{start_hour:02d}:00", f"{end_hour:02d}:00",
                       f"Study {subject} - Focus on weak areas"))
    
    conn.commit()
    conn.close()
    return True

def generate_study_schedule(student_id, features):
    """Fallback study schedule generation"""
    return generate_custom_study_schedule(student_id, features['study_hours'], features)

def analyze_learning_patterns():
    """Group students by learning patterns using K-Means"""
    conn = sqlite3.connect(app.config['DATABASE'])
    
    # Get student learning data
    query = '''
        SELECT s.id, s.study_hours_per_day, s.library_usage, 
               s.class_participation, AVG(q.score) as quiz_avg,
               s.attendance_percentage, s.cgpa
        FROM students s
        LEFT JOIN quizzes q ON s.id = q.student_id
        GROUP BY s.id
        HAVING s.study_hours_per_day IS NOT NULL
    '''
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    if len(df) < 10:
        return None
    
    # Encode categorical variables with safe handling
    library_map = {'Frequent': 3, 'Occasional': 2, 'Rare': 1}
    participation_map = {'Active': 3, 'Moderate': 2, 'Low': 1}
    
    df['library_score'] = df['library_usage'].map(library_map).fillna(1)
    df['participation_score'] = df['class_participation'].map(participation_map).fillna(1)
    
    # Features for clustering
    features = ['study_hours_per_day', 'library_score', 'participation_score', 
                'quiz_avg', 'attendance_percentage', 'cgpa']
    X = df[features].fillna(0)
    
    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=4, random_state=42)
    df['pattern_group'] = kmeans.fit_predict(X)
    
    # Store patterns in database
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    for _, row in df.iterrows():
        c.execute('''INSERT OR REPLACE INTO learning_patterns (student_id, pattern_group)
                     VALUES (?, ?)''', (row['id'], row['pattern_group']))
    conn.commit()
    conn.close()
    
    # Analyze each group
    patterns = {}
    for group in range(4):
        group_data = df[df['pattern_group'] == group]
        patterns[f'Group_{group}'] = {
            'size': len(group_data),
            'avg_study_hours': float(group_data['study_hours_per_day'].mean()),
            'avg_quiz_score': float(group_data['quiz_avg'].mean()),
            'avg_cgpa': float(group_data['cgpa'].mean()),
            'avg_attendance': float(group_data['attendance_percentage'].mean())
        }
    
    return patterns

def get_student_learning_pattern(student_id):
    """Determine which learning pattern group a student belongs to"""
    conn = None
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        c.execute('''SELECT pattern_group FROM learning_patterns WHERE student_id = ?''', (student_id,))
        result = c.fetchone()
        
        if result and result[0] is not None:
            group = result[0]
            if group == 0:
                return "High Achiever - Excellent performance across all metrics"
            elif group == 1:
                return "Consistent Learner - Good performance with room for improvement"
            elif group == 2:
                return "Average Performer - Needs to increase study hours"
            elif group == 3:
                return "At-Risk - Requires immediate intervention"
        
        # Fallback to rule-based
        c.execute('''SELECT study_hours_per_day, cgpa FROM students WHERE id = ?''', (student_id,))
        student = c.fetchone()
        
        if student:
            study_hours = student[0] if student[0] is not None else 0
            cgpa = student[1] if student[1] is not None else 0
            
            if study_hours >= 5 and cgpa >= 8:
                return "High Achiever"
            elif study_hours >= 3 and cgpa >= 6:
                return "Average Learner"
            else:
                return "Needs Improvement"
        
        return "Pattern Unknown"
    except Exception as e:
        print(f"Error in get_student_learning_pattern: {e}")
        return "Unable to determine pattern"
    finally:
        if conn:
            conn.close()

def analyze_performance_trend(student_id):
    """Analyze student's performance trend over time"""
    conn = None
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        # Get quiz scores over time
        c.execute('''SELECT quiz_date, score FROM quizzes 
                     WHERE student_id = ? 
                     ORDER BY quiz_date''', (student_id,))
        quiz_data = c.fetchall()
        
        # Get risk history
        c.execute('''SELECT recorded_date, risk_score FROM risk_history 
                     WHERE student_id = ? 
                     ORDER BY recorded_date''', (student_id,))
        risk_data = c.fetchall()
        
        trends = {}
        
        # Analyze quiz trend
        if len(quiz_data) >= 3:
            quiz_scores = [q[1] for q in quiz_data if q[1] is not None]
            if len(quiz_scores) >= 3:
                import numpy as np
                from scipy import stats
                
                x = np.arange(len(quiz_scores))
                
                # Linear regression for trend
                slope, intercept, r_value, p_value, std_err = stats.linregress(x, quiz_scores)
                
                # Moving Average
                window = min(3, len(quiz_scores))
                moving_avg = np.convolve(quiz_scores, np.ones(window)/window, mode='valid')
                
                trends['quiz'] = {
                    'slope': float(slope),
                    'trend': 'improving' if slope > 0 else 'declining' if slope < 0 else 'stable',
                    'r_squared': float(r_value**2),
                    'moving_average': [float(x) for x in moving_avg] if len(moving_avg) > 0 else [],
                    'volatility': float(np.std(quiz_scores))
                }
            else:
                trends['quiz'] = {'trend': 'insufficient_data'}
        else:
            trends['quiz'] = {'trend': 'insufficient_data'}
        
        # Analyze risk trend
        if len(risk_data) >= 3:
            risk_scores = [r[1] for r in risk_data if r[1] is not None]
            if len(risk_scores) >= 3:
                import numpy as np
                from scipy import stats
                
                x = np.arange(len(risk_scores))
                
                slope, intercept, r_value, p_value, std_err = stats.linregress(x, risk_scores)
                
                trends['risk'] = {
                    'slope': float(slope),
                    'trend': 'decreasing' if slope < 0 else 'increasing' if slope > 0 else 'stable',
                    'current_risk': float(risk_scores[-1]) if risk_scores else 0,
                    'risk_change': float(risk_scores[-1] - risk_scores[0]) if len(risk_scores) > 1 else 0
                }
        
        return trends
    except Exception as e:
        print(f"Error in analyze_performance_trend: {e}")
        return {}
    finally:
        if conn:
            conn.close()

def detect_anomalies():
    """Detect anomalous student behavior using Isolation Forest"""
    conn = sqlite3.connect(app.config['DATABASE'])
    
    # Get student data
    query = '''
        SELECT id, attendance_percentage, study_hours_per_day, 
               counseling_sessions, backlogs
        FROM students
        WHERE attendance_percentage IS NOT NULL
    '''
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    if len(df) < 10:
        return []
    
    # Features for anomaly detection with safe handling
    features = ['attendance_percentage', 'study_hours_per_day', 
                'counseling_sessions', 'backlogs']
    
    # Replace None with 0 for numeric columns
    for col in features:
        df[col] = df[col].fillna(0)
    
    X = df[features].values
    
    # Train Isolation Forest
    iso_forest = IsolationForest(contamination=0.1, random_state=42)
    df['anomaly'] = iso_forest.fit_predict(X)
    df['anomaly_score'] = iso_forest.score_samples(X)
    
    # Get anomalous students
    anomalies = df[df['anomaly'] == -1].to_dict('records')
    
    return anomalies

def monitor_student_behavior(student_id):
    """Monitor individual student for behavioral anomalies"""
    conn = None
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        # Get student's recent data
        c.execute('''SELECT attendance_percentage, study_hours_per_day,
                            counseling_sessions, backlogs
                     FROM students WHERE id = ?''', (student_id,))
        student = c.fetchone()
        
        # Get threshold-based alerts
        alerts = []
        
        if student:
            # Attendance threshold with safe None handling
            attendance = student[0] if student[0] is not None else 100
            if attendance < 75:
                alerts.append({
                    'type': 'Low Attendance',
                    'severity': 'High' if attendance < 60 else 'Medium',
                    'message': f'Attendance is {attendance:.1f}% (below 75% threshold)'
                })
            
            # Study hours threshold
            study_hours = student[1] if student[1] is not None else 3
            if study_hours < 3:
                alerts.append({
                    'type': 'Low Study Hours',
                    'severity': 'Medium',
                    'message': f'Study hours ({study_hours:.1f}/day) below recommended minimum'
                })
            
            # Backlogs threshold
            backlogs = student[3] if student[3] is not None else 0
            if backlogs > 2:
                alerts.append({
                    'type': 'Multiple Backlogs',
                    'severity': 'High' if backlogs > 4 else 'Medium',
                    'message': f'Student has {backlogs} backlogs'
                })
            
            # Counseling threshold
            counseling = student[2] if student[2] is not None else 0
            if counseling > 5:
                alerts.append({
                    'type': 'Frequent Counseling',
                    'severity': 'Medium',
                    'message': f'Student has attended {counseling} counseling sessions'
                })
        
        return alerts
    except Exception as e:
        print(f"Error in monitor_student_behavior: {e}")
        return []
    finally:
        if conn:
            conn.close()

def generate_scoreboard(department=None, semester=None):
    """Generate student scoreboard with rankings"""
    conn = None
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        query = '''SELECT s.id, s.student_id, s.name, s.department, s.semester,
                          s.cgpa, s.attendance_percentage,
                          (SELECT AVG(score) FROM quizzes WHERE student_id = s.id) as quiz_avg
                   FROM students s
                   WHERE s.cgpa IS NOT NULL'''
        
        params = []
        if department:
            query += " AND s.department = ?"
            params.append(department)
        if semester:
            query += " AND s.semester = ?"
            params.append(semester)
        
        c.execute(query, params)
        students = c.fetchall()
        
        # Calculate composite score
        scoreboard = []
        for student in students:
            # Weighted composite score with safe None handling
            cgpa = student[5] if student[5] is not None else 0
            attendance = student[6] if student[6] is not None else 0
            quiz_avg = student[7] if student[7] is not None else 0
            
            cgpa_score = cgpa * 10  # Convert to percentage
            composite = (cgpa_score * 0.5) + (attendance * 0.3) + (quiz_avg * 0.2)
            
            scoreboard.append({
                'id': student[0],
                'student_id': student[1],
                'name': student[2],
                'department': student[3] if student[3] else 'Not specified',
                'semester': student[4] if student[4] else 1,
                'cgpa': float(cgpa),
                'attendance': float(attendance),
                'quiz_avg': float(quiz_avg),
                'composite_score': float(composite)
            })
        
        # Sort by composite score
        scoreboard.sort(key=lambda x: x['composite_score'], reverse=True)
        
        # Add ranks
        for i, student in enumerate(scoreboard, 1):
            student['rank'] = i
        
        return scoreboard
    except Exception as e:
        print(f"Error in generate_scoreboard: {e}")
        return []
    finally:
        if conn:
            conn.close()
            
@app.route('/debug/parents')
@login_required
@role_required('teacher')
def debug_parents():
    """Check parent accounts in database"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get all parents with their linked students
    c.execute('''SELECT p.*, u.email, u.name, s.name as student_name, s.student_id 
                 FROM parents p
                 JOIN users u ON p.user_id = u.id
                 LEFT JOIN students s ON p.student_id = s.id''')
    parents = c.fetchall()
    
    # Get column names
    c.execute("PRAGMA table_info(parents)")
    columns = [col[1] for col in c.fetchall()]
    columns.extend(['user_email', 'user_name', 'student_name', 'student_id_code'])
    
    result = []
    for parent in parents:
        parent_dict = dict(zip(columns, parent))
        result.append(parent_dict)
    
    conn.close()
    
    return jsonify({
        'total_parents': len(result),
        'parents': result
    })            
            
@app.route('/debug/db_test')
@login_required
def debug_db_test():
    """Test database connection"""
    results = {}
    try:
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        # Test students table
        c.execute("SELECT COUNT(*) FROM students")
        results['students_count'] = c.fetchone()[0]
        
        # Test risk_history table
        c.execute("SELECT COUNT(*) FROM risk_history")
        results['risk_history_count'] = c.fetchone()[0]
        
        # Test current user
        c.execute("SELECT id FROM students WHERE user_id = ?", (session['user_id'],))
        student = c.fetchone()
        results['student_found'] = student is not None
        if student:
            results['student_id'] = student[0]
        
        conn.close()
        results['status'] = 'success'
    except Exception as e:
        results['status'] = 'error'
        results['error'] = str(e)
    
    return jsonify(results)

def get_student_rank(student_id):
    """Get individual student's rank"""
    try:
        scoreboard = generate_scoreboard()
        for student in scoreboard:
            if student['id'] == student_id:
                return {
                    'rank': student['rank'],
                    'total': len(scoreboard),
                    'percentile': ((len(scoreboard) - student['rank'] + 1) / len(scoreboard)) * 100
                }
    except Exception as e:
        print(f"Error in get_student_rank: {e}")
    return None

def generate_parent_report(student_id):
    """Generate natural language report for parents"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get student data
    c.execute('''SELECT * FROM students WHERE id = ?''', (student_id,))
    student = c.fetchone()
    
    if not student:
        conn.close()
        return None
    
    # Get column names
    c.execute("PRAGMA table_info(students)")
    columns = [col[1] for col in c.fetchall()]
    
    # Get quiz performance
    c.execute('''SELECT AVG(score) FROM quizzes WHERE student_id = ?''', (student_id,))
    quiz_avg_result = c.fetchone()
    quiz_avg = quiz_avg_result[0] if quiz_avg_result and quiz_avg_result[0] is not None else 0
    
    # Get risk history
    c.execute('''SELECT risk_score FROM risk_history 
                 WHERE student_id = ? ORDER BY recorded_date DESC LIMIT 2''', (student_id,))
    risk_history = c.fetchall()
    
    # Get recent meetings
    c.execute('''SELECT meeting_date, agenda, status FROM meetings 
                 WHERE student_id = ? ORDER BY meeting_date DESC LIMIT 3''', (student_id,))
    meetings = c.fetchall()
    
    conn.close()
    
    student_dict = dict(zip(columns, student))
    
    # Generate natural language report
    report = []
    
    # Introduction
    report.append("=" * 60)
    report.append(f"ACADEMIC PROGRESS REPORT")
    report.append("=" * 60)
    report.append(f"Student Name: {student_dict.get('name', 'N/A')}")
    report.append(f"Student ID: {student_dict.get('student_id', 'N/A')}")
    report.append(f"Department: {student_dict.get('department', 'N/A')}")
    report.append(f"Semester: {student_dict.get('semester', 'N/A')}")
    report.append(f"Report Date: {datetime.now().strftime('%B %d, %Y')}")
    report.append("=" * 60)
    report.append("")
    
    # Academic Performance
    report.append("ACADEMIC PERFORMANCE:")
    report.append("-" * 30)
    
    cgpa = student_dict.get('cgpa')
    if cgpa is not None:
        cgpa = float(cgpa)
        if cgpa >= 8:
            report.append(f"✅ Your child is performing EXCELLENTLY with a CGPA of {cgpa:.2f}. Keep up the great work!")
        elif cgpa >= 6:
            report.append(f"⚠️ Your child has a SATISFACTORY CGPA of {cgpa:.2f}. There's room for improvement.")
        else:
            report.append(f"❌ Your child's CGPA is {cgpa:.2f}, which NEEDS ATTENTION. Please encourage more focus on studies.")
    else:
        report.append("• No CGPA data available.")
    
    # Attendance
    attendance = student_dict.get('attendance_percentage')
    if attendance is not None:
        attendance = float(attendance)
        if attendance >= 75:
            report.append(f"✅ Attendance is GOOD at {attendance:.1f}%.")
        else:
            report.append(f"❌ Attendance is LOW at {attendance:.1f}%. This needs immediate attention.")
    
    # Backlogs
    backlogs = student_dict.get('backlogs')
    if backlogs is not None and int(backlogs) > 0:
        report.append(f"⚠️ Your child has {int(backlogs)} backlog(s) to clear.")
    
    # Study Hours
    study_hours = student_dict.get('study_hours_per_day')
    if study_hours is not None:
        study_hours = float(study_hours)
        if study_hours >= 4:
            report.append(f"✅ Study hours are GOOD at {study_hours:.1f} hours per day.")
        else:
            report.append(f"⚠️ Study hours are LOW at {study_hours:.1f} hours per day. Recommended: 4-5 hours.")
    
    # Quiz Performance
    if quiz_avg:
        quiz_avg = float(quiz_avg)
        if quiz_avg >= 70:
            report.append(f"✅ Quiz performance is EXCELLENT with an average of {quiz_avg:.1f}%.")
        elif quiz_avg >= 50:
            report.append(f"⚠️ Quiz performance is AVERAGE at {quiz_avg:.1f}%. Regular practice would help.")
        else:
            report.append(f"❌ Quiz scores are LOW at {quiz_avg:.1f}%. More practice is recommended.")
    
    report.append("")
    
    # Risk Assessment
    report.append("RISK ASSESSMENT:")
    report.append("-" * 30)
    risk_level = student_dict.get('risk_level', 'Low')
    risk_score = student_dict.get('risk_score')
    risk_score = float(risk_score) if risk_score is not None else 0
    
    if risk_level == 'Low':
        report.append(f"✅ Your child is at LOW RISK (Score: {risk_score:.1f}%). They are on the right track!")
    elif risk_level == 'Medium':
        report.append(f"⚠️ Your child is at MEDIUM RISK (Score: {risk_score:.1f}%). Some intervention may be needed.")
        report.append("   Recommended actions: Increase study hours, improve attendance, focus on weak subjects.")
    else:
        report.append(f"❌ Your child is at HIGH RISK (Score: {risk_score:.1f}%). IMMEDIATE ATTENTION REQUIRED!")
        report.append("   URGENT actions needed: Schedule a meeting with teachers, create strict study schedule.")
    
    # Risk Trend
    if len(risk_history) >= 2:
        first_risk = risk_history[0][0] if risk_history[0][0] is not None else 0
        second_risk = risk_history[1][0] if risk_history[1][0] is not None else 0
        if first_risk > second_risk:
            change = first_risk - second_risk
            report.append(f"⚠️ Risk score has INCREASED by {change:.1f}%.")
        elif first_risk < second_risk:
            change = second_risk - first_risk
            report.append(f"✅ Risk score has DECREASED by {change:.1f}%.")
    
    report.append("")
    
    # Recent Meetings
    if meetings:
        report.append("RECENT MEETINGS:")
        report.append("-" * 30)
        for meeting in meetings[:3]:
            meeting_date = meeting[0] if meeting[0] else 'Date not set'
            agenda = meeting[1] if meeting[1] else 'No agenda'
            status = meeting[2] if meeting[2] else 'Unknown'
            report.append(f"• {meeting_date}: {agenda} - Status: {status}")
    else:
        report.append("No recent meetings scheduled.")
    
    report.append("")
    
    # Recommendations
    report.append("PERSONALIZED RECOMMENDATIONS:")
    report.append("-" * 30)
    
    if study_hours is not None and study_hours < 4:
        report.append("📚 Increase daily study hours to at least 4-5 hours.")
    
    library_usage = student_dict.get('library_usage')
    if library_usage == 'Rare':
        report.append("📖 Encourage more library usage for focused study.")
    
    class_participation = student_dict.get('class_participation')
    if class_participation == 'Low':
        report.append("🗣️ Motivate your child to participate more in class discussions.")
    
    stress_level = student_dict.get('stress_level')
    if stress_level == 'High':
        report.append("🧘 Your child reports high stress levels. Consider discussing stress management techniques.")
    
    mental_health_support = student_dict.get('mental_health_support')
    if mental_health_support == 'No':
        report.append("❤️ Consider discussing mental health support options with your child.")
    
    extracurricular = student_dict.get('extracurricular_participation')
    if extracurricular == 'No':
        report.append("🎯 Encourage participation in extracurricular activities for overall development.")
    
    report.append("")
    report.append("=" * 60)
    report.append("This report was automatically generated by the Student Performance Monitoring System.")
    report.append("For more details, please log in to the parent portal.")
    report.append("=" * 60)
    
    return '\n'.join(report)

class RiskEscalationEngine:
    def __init__(self):
        self.escalation_rules = [
            {
                'name': 'Critical Risk Rule',
                'condition': lambda s: s.get('risk_level') == 'High' and s.get('risk_score', 0) > 80,
                'action': 'immediate_intervention',
                'priority': 1,
                'notify': ['teacher', 'parent', 'admin']
            },
            {
                'name': 'Rapid Deterioration Rule',
                'condition': lambda s: s.get('risk_trend') == 'rapid_increase' and s.get('risk_change', 0) > 20,
                'action': 'urgent_review',
                'priority': 2,
                'notify': ['teacher']
            },
            {
                'name': 'Attendance Alert Rule',
                'condition': lambda s: s.get('attendance', 100) < 60,
                'action': 'attendance_intervention',
                'priority': 2,
                'notify': ['teacher', 'parent']
            },
            {
                'name': 'Academic Alert Rule',
                'condition': lambda s: s.get('cgpa', 10) < 5.0 or s.get('backlogs', 0) > 3,
                'action': 'academic_support',
                'priority': 2,
                'notify': ['teacher']
            },
            {
                'name': 'Behavioral Alert Rule',
                'condition': lambda s: s.get('counseling_sessions', 0) > 5 or s.get('stress_level') == 'High',
                'action': 'counseling_referral',
                'priority': 3,
                'notify': ['counselor']
            },
            {
                'name': 'Sustained Low Performance Rule',
                'condition': lambda s: s.get('performance_trend') == 'declining' and s.get('consecutive_declines', 0) > 2,
                'action': 'performance_review',
                'priority': 3,
                'notify': ['teacher']
            }
        ]
    
    def evaluate_student(self, student_data):
        """Evaluate a student against all escalation rules"""
        triggered_rules = []
        
        for rule in self.escalation_rules:
            try:
                if rule['condition'](student_data):
                    triggered_rules.append({
                        'rule': rule['name'],
                        'action': rule['action'],
                        'priority': rule['priority'],
                        'notify': rule['notify']
                    })
            except:
                continue
        
        return triggered_rules
    
    def escalate_if_needed(self, student_id):
        """Check and escalate if rules are triggered"""
        conn = sqlite3.connect(app.config['DATABASE'])
        c = conn.cursor()
        
        # Get comprehensive student data
        c.execute('''SELECT s.*, 
                            (SELECT AVG(score) FROM quizzes WHERE student_id = s.id) as quiz_avg,
                            (SELECT risk_score FROM risk_history 
                             WHERE student_id = s.id ORDER BY recorded_date DESC LIMIT 1 OFFSET 1) as prev_risk
                     FROM students s
                     WHERE s.id = ?''', (student_id,))
        student = c.fetchone()
        
        if not student:
            conn.close()
            return []
        
        # Get column names
        c.execute("PRAGMA table_info(students)")
        columns = [col[1] for col in c.fetchall()]
        columns.extend(['quiz_avg', 'prev_risk'])
        
        student_dict = dict(zip(columns, student))
        
        # Calculate additional metrics with safe handling
        current_risk = student_dict.get('risk_score')
        prev_risk = student_dict.get('prev_risk')
        current_risk = float(current_risk) if current_risk is not None else 0
        prev_risk = float(prev_risk) if prev_risk is not None else current_risk
        
        student_dict['risk_change'] = current_risk - prev_risk
        
        if student_dict.get('risk_change', 0) > 15:
            student_dict['risk_trend'] = 'rapid_increase'
        elif student_dict.get('risk_change', 0) > 5:
            student_dict['risk_trend'] = 'increasing'
        else:
            student_dict['risk_trend'] = 'stable'
        
        # Check quiz trend (simplified)
        c.execute('''SELECT score FROM quizzes 
                     WHERE student_id = ? 
                     ORDER BY quiz_date DESC LIMIT 3''', (student_id,))
        recent_quizzes = [q[0] for q in c.fetchall() if q[0] is not None]
        
        if len(recent_quizzes) >= 2:
            declines = 0
            for i in range(len(recent_quizzes)-1):
                if recent_quizzes[i] < recent_quizzes[i+1]:
                    declines += 1
            student_dict['consecutive_declines'] = declines
        
        # Add attendance with safe handling
        student_dict['attendance'] = float(student_dict.get('attendance_percentage') or 100)
        student_dict['cgpa'] = float(student_dict.get('cgpa') or 10)
        student_dict['backlogs'] = int(student_dict.get('backlogs') or 0)
        student_dict['counseling_sessions'] = int(student_dict.get('counseling_sessions') or 0)
        
        conn.close()
        
        # Evaluate rules
        triggered = self.evaluate_student(student_dict)
        
        # Log escalations and send notifications
        if triggered:
            log_escalations(student_id, triggered)
            send_escalation_notifications(student_id, triggered, student_dict)
        
        return triggered

def log_escalations(student_id, triggered_rules):
    """Log risk escalations to database"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    for rule in triggered_rules:
        c.execute('''INSERT INTO risk_escalations (student_id, rule_name, action, priority)
                     VALUES (?, ?, ?, ?)''',
                  (student_id, rule['rule'], rule['action'], rule['priority']))
    
    conn.commit()
    conn.close()

def send_escalation_notifications(student_id, triggered_rules, student_data):
    """Send notifications for escalated risks"""
    # This would integrate with email/SMS system
    for rule in triggered_rules:
        print(f"ESCALATION: Student {student_id} triggered rule '{rule['rule']}'")
        print(f"Action required: {rule['action']}")
        print(f"Notify: {', '.join(rule['notify'])}")
        print(f"Student data: CGPA={student_data.get('cgpa')}, "
              f"Risk={student_data.get('risk_level')} "
              f"({student_data.get('risk_score', 0):.1f}%)")

def check_risk_escalation(student_id, new_score, new_level):
    """Check if risk has increased and send alerts"""
    global risk_engine
    if risk_engine is None:
        risk_engine = RiskEscalationEngine()
    
    # Get previous risk score
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    c.execute('''SELECT risk_score, risk_level FROM risk_history 
                 WHERE student_id = ? 
                 ORDER BY recorded_date DESC LIMIT 1 OFFSET 1''', (student_id,))
    prev = c.fetchone()
    conn.close()
    
    if prev:
        prev_score = prev[0] if prev[0] is not None else 0
        prev_level = prev[1] if prev[1] else 'Low'
        
        # Check for significant increase
        if new_score - prev_score > 15 or (new_level == 'High' and prev_level != 'High'):
            # Get teacher email
            conn = sqlite3.connect(app.config['DATABASE'])
            c = conn.cursor()
            c.execute('''SELECT u.email FROM teachers t 
                         JOIN users u ON t.user_id = u.id 
                         WHERE t.department = (SELECT department FROM students WHERE id = ?)
                         LIMIT 1''', (student_id,))
            teacher = c.fetchone()
            conn.close()
            
            if teacher:
                print(f"ALERT: Student {student_id} risk increased to {new_level}")
    
    # Run full escalation check
    if risk_engine:
        risk_engine.escalate_if_needed(student_id)

def analyze_risk_factors(student):
    """Analyze risk factors for a student"""
    factors = []
    
    try:
        if student and len(student) > 12:
            # Attendance risk
            attendance = student[12] if student[12] is not None else 100
            if attendance < 75:
                factors.append({
                    'factor': 'Low Attendance',
                    'impact': 'High',
                    'suggestion': 'Try to maintain attendance above 75% to avoid academic penalties'
                })
            
            # CGPA risk
            cgpa = student[13] if student[13] is not None else 10
            if cgpa < 6.0:
                factors.append({
                    'factor': 'Low CGPA',
                    'impact': 'High',
                    'suggestion': 'Focus on improving grades in core subjects'
                })
            
            # Backlogs risk
            backlogs = student[15] if student[15] is not None else 0
            if backlogs > 0:
                factors.append({
                    'factor': f'{backlogs} Backlog(s)',
                    'impact': 'High',
                    'suggestion': 'Clear backlogs by focusing on failed subjects'
                })
            
            # Study hours risk
            study_hours = student[22] if len(student) > 22 and student[22] is not None else 3
            if study_hours < 3:
                factors.append({
                    'factor': 'Insufficient Study Hours',
                    'impact': 'Medium',
                    'suggestion': 'Increase daily study time to at least 4-5 hours'
                })
            
            # Library usage risk
            library_usage = student[24] if len(student) > 24 else 'Occasional'
            if library_usage == 'Rare':
                factors.append({
                    'factor': 'Rare Library Usage',
                    'impact': 'Medium',
                    'suggestion': 'Utilize library resources and study groups'
                })
            
            # Stress level risk
            stress_level = student[27] if len(student) > 27 else 'Medium'
            if stress_level == 'High':
                factors.append({
                    'factor': 'High Stress',
                    'impact': 'High',
                    'suggestion': 'Consider counseling sessions and stress management techniques'
                })
    except Exception as e:
        print(f"Error in analyze_risk_factors: {e}")
    
    return factors

# Database maintenance functions
def fix_database_data_types():
    """Fix any data type issues in the database"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Get all students
    c.execute("SELECT id, attendance_percentage, cgpa, study_hours_per_day, risk_score FROM students")
    students = c.fetchall()
    
    for student in students:
        student_id = student[0]
        updates = []
        
        # Fix attendance_percentage
        if student[1] is not None:
            try:
                float(student[1])
            except (ValueError, TypeError):
                updates.append(("attendance_percentage", 75.0))
        
        # Fix cgpa
        if student[2] is not None:
            try:
                float(student[2])
            except (ValueError, TypeError):
                updates.append(("cgpa", 7.0))
        
        # Fix study_hours_per_day
        if student[3] is not None:
            try:
                float(student[3])
            except (ValueError, TypeError):
                updates.append(("study_hours_per_day", 3.0))
        
        # Fix risk_score
        if student[4] is not None:
            try:
                float(student[4])
            except (ValueError, TypeError):
                updates.append(("risk_score", 0.0))
        
        # Apply updates
        for field, value in updates:
            c.execute(f"UPDATE students SET {field} = ? WHERE id = ?", (value, student_id))
            print(f"Fixed {field} for student {student_id}")
    
    conn.commit()
    conn.close()
    print("Database data types fixed")

# Initialize quiz questions
def init_quiz_questions():
    """Initialize quiz questions if none exist"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Check if questions exist
    c.execute("SELECT COUNT(*) FROM quiz_questions")
    count = c.fetchone()[0]
    
    if count == 0:
        print("Initializing quiz questions...")
        
        # Computer Science Questions
        cs_questions = [
            # Easy
            ('Computer Science', 'Easy', 'What does CPU stand for?', 
             'Central Processing Unit', 'Computer Personal Unit', 'Central Program Utility', 'Core Processing Unit', 'A', 
             'CPU is the brain of the computer that performs all calculations'),
            ('Computer Science', 'Easy', 'Which of these is a programming language?',
             'HTML', 'Python', 'HTTP', 'FTP', 'B',
             'Python is a programming language, others are protocols or markup languages'),
            ('Computer Science', 'Easy', 'What is the full form of RAM?',
             'Random Access Memory', 'Read Access Memory', 'Run Access Memory', 'Rapid Access Memory', 'A',
             'RAM is temporary memory that can be read and written randomly'),
            ('Computer Science', 'Easy', 'Which is an input device?',
             'Monitor', 'Printer', 'Keyboard', 'Speaker', 'C',
             'Keyboard is used to input data into the computer'),
            ('Computer Science', 'Easy', 'What is the base of binary number system?',
             '2', '8', '10', '16', 'A',
             'Binary system uses only 0 and 1, hence base 2'),
            
            # Medium
            ('Computer Science', 'Medium', 'What is the time complexity of binary search?', 
             'O(n)', 'O(log n)', 'O(n^2)', 'O(1)', 'B', 
             'Binary search divides the array in half each time, giving logarithmic time complexity'),
            ('Computer Science', 'Medium', 'Which of the following is not an OOP concept?',
             'Inheritance', 'Polymorphism', 'Encapsulation', 'Compilation', 'D',
             'Compilation is a process, not an OOP concept'),
            ('Computer Science', 'Medium', 'What is a variable in programming?',
             'A fixed value', 'A storage location', 'A function', 'A loop', 'B',
             'A variable stores data that can be changed during program execution'),
            ('Computer Science', 'Medium', 'Which data structure uses FIFO?',
             'Stack', 'Queue', 'Array', 'Tree', 'B',
             'Queue follows First-In-First-Out principle'),
            ('Computer Science', 'Medium', 'What does SQL stand for?',
             'Structured Query Language', 'Simple Query Language', 'Standard Query Language', 'System Query Language', 'A',
             'SQL is used to manage and query databases'),
            
            # Hard
            ('Computer Science', 'Hard', 'What is a deadlock in operating systems?',
             'Program crash', 'Infinite loop', 'Processes waiting indefinitely', 'Memory leak', 'C',
             'Deadlock occurs when processes wait indefinitely for resources held by each other'),
            ('Computer Science', 'Hard', 'What is the full form of DNS?',
             'Domain Name System', 'Digital Network Service', 'Data Network System', 'Domain Network Service', 'A',
             'DNS converts domain names to IP addresses'),
            ('Computer Science', 'Hard', 'Which sorting algorithm has worst-case O(n^2)?',
             'Merge Sort', 'Quick Sort', 'Heap Sort', 'Bubble Sort', 'D',
             'Bubble Sort has O(n^2) time complexity in worst case'),
        ]
        
        # Electronics Questions
        electronics_questions = [
            ('Electronics', 'Easy', 'What is the unit of resistance?',
             'Volt', 'Ampere', 'Ohm', 'Watt', 'C',
             'Resistance is measured in Ohms (Ω)'),
            ('Electronics', 'Easy', 'What does LED stand for?',
             'Light Emitting Diode', 'Liquid Electron Display', 'Light Electron Device', 'Liquid Emitting Diode', 'A',
             'LED is a semiconductor light source'),
            ('Electronics', 'Medium', 'Which law states that current is proportional to voltage?',
             'Faraday\'s Law', 'Ohm\'s Law', 'Kirchhoff\'s Law', 'Newton\'s Law', 'B',
             'Ohm\'s Law states V = IR'),
            ('Electronics', 'Hard', 'What is the function of a transistor?',
             'Store data', 'Amplify signals', 'Generate power', 'Display output', 'B',
             'Transistors can amplify or switch electronic signals'),
        ]
        
        # Mechanical Questions
        mechanical_questions = [
            ('Mechanical', 'Easy', 'What is the SI unit of force?',
             'Joule', 'Newton', 'Watt', 'Pascal', 'B',
             'Force is measured in Newtons'),
            ('Mechanical', 'Easy', 'Which law states that energy cannot be created or destroyed?',
             'Newton\'s First Law', 'Conservation of Energy', 'Bernoulli\'s Principle', 'Hooke\'s Law', 'B',
             'Energy can only be converted from one form to another'),
        ]
        
        # Civil Questions
        civil_questions = [
            ('Civil', 'Easy', 'What is the most common building material?',
             'Steel', 'Wood', 'Concrete', 'Glass', 'C',
             'Concrete is the most widely used building material'),
            ('Civil', 'Medium', 'What does RCC stand for in construction?',
             'Reinforced Cement Concrete', 'Rapid Cement Construction', 'Reinforced Concrete Column', 'Rapid Concrete Cement', 'A',
             'RCC uses steel reinforcement to increase strength'),
        ]
        
        # General Questions
        general_questions = [
            ('General', 'Easy', 'What is the full form of CPU?',
             'Central Processing Unit', 'Computer Personal Unit', 'Central Program Utility', 'Core Processing Unit', 'A',
             'CPU stands for Central Processing Unit'),
            ('General', 'Easy', 'What is 5 + 7?',
             '11', '12', '13', '14', 'B',
             '5 + 7 equals 12'),
            ('General', 'Medium', 'Who is known as the father of computers?',
             'Alan Turing', 'Charles Babbage', 'Bill Gates', 'Steve Jobs', 'B',
             'Charles Babbage designed the first mechanical computer'),
            ('General', 'Hard', 'What year was the first iPhone released?',
             '2005', '2006', '2007', '2008', 'C',
             'The first iPhone was released in 2007'),
        ]
        
        # Insert all questions
        all_questions = cs_questions + electronics_questions + mechanical_questions + civil_questions + general_questions
        
        for q in all_questions:
            try:
                c.execute('''INSERT INTO quiz_questions 
                            (subject, difficulty, question, option_a, option_b, option_c, option_d, correct_answer, explanation)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''', q)
            except Exception as e:
                print(f"Error inserting question: {e}")
        
        conn.commit()
        print(f"Inserted {len(all_questions)} quiz questions")
    
    conn.close()

# Initialize sample data
def init_sample_data():
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    # Check if we have any users
    c.execute("SELECT COUNT(*) FROM users")
    count = c.fetchone()[0]
    
    if count == 0:
        # Create sample teacher
        teacher_password = generate_password_hash('teacher123')
        c.execute("INSERT INTO users (email, password, role, name) VALUES (?, ?, ?, ?)",
                 ('teacher@example.com', teacher_password, 'teacher', 'Dr. Sharma'))
        teacher_user_id = c.lastrowid
        c.execute("INSERT INTO teachers (user_id, name, department) VALUES (?, ?, ?)",
                 (teacher_user_id, 'Dr. Sharma', 'Computer Science'))
        
        # Create sample parent
        parent_password = generate_password_hash('parent123')
        c.execute("INSERT INTO users (email, password, role, name) VALUES (?, ?, ?, ?)",
                 ('parent@example.com', parent_password, 'parent', 'Mr. Kumar'))
        
        # Create sample students
        sample_students = [
            ('student1@example.com', 'Aarav Sharma', 19, 'Male', 'General', 'Computer Science', 3, 85.5, 8.2, 0),
            ('student2@example.com', 'Priya Patel', 20, 'Female', 'OBC', 'Electronics', 5, 72.3, 7.1, 2),
            ('student3@example.com', 'Rahul Kumar', 18, 'Male', 'SC', 'Mechanical', 1, 91.2, 8.9, 0),
            ('student4@example.com', 'Anjali Singh', 21, 'Female', 'General', 'Computer Science', 7, 68.4, 6.5, 3),
        ]
        
        for email, name, age, gender, category, dept, sem, attendance, cgpa, backlogs in sample_students:
            student_password = generate_password_hash('student123')
            c.execute("INSERT INTO users (email, password, role, name) VALUES (?, ?, ?, ?)",
                     (email, student_password, 'student', name))
            student_user_id = c.lastrowid
            
            c.execute('''INSERT INTO students 
                        (user_id, student_id, name, age, gender, category, department, semester, 
                         attendance_percentage, cgpa, backlogs, scholarship_status)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                     (student_user_id, f"STU{student_user_id:04d}", name, age, gender, category,
                      dept, sem, attendance, cgpa, backlogs, 'No'))
            
            # Calculate initial risk for each student
            student_id = c.lastrowid
            calculate_risk_score(student_id)
        
        conn.commit()
    
    conn.close()

# Initialize all ML models and systems on startup
def initialize_all_systems():
    print("Initializing ML models...")
    train_ml_models()
    
    print("Analyzing learning patterns...")
    patterns = analyze_learning_patterns()
    if patterns:
        print(f"Found {len(patterns)} learning pattern groups")
    
    print("Checking for anomalies...")
    anomalies = detect_anomalies()
    print(f"Found {len(anomalies)} anomalous students")
    
    print("Initializing risk escalation engine...")
    global risk_engine
    risk_engine = RiskEscalationEngine()
    
    print("All systems initialized successfully!")

# Admin route for recalculating risk
@app.route('/admin/recalculate_risk')
@login_required
@role_required('teacher')
def recalculate_all_risk():
    """Admin function to recalculate all student risk scores"""
    conn = sqlite3.connect(app.config['DATABASE'])
    c = conn.cursor()
    
    c.execute("SELECT id FROM students")
    students = c.fetchall()
    conn.close()
    
    count = 0
    for student in students:
        calculate_risk_score(student[0])
        count += 1
    
    flash(f'Recalculated risk scores for {count} students', 'success')
    return redirect(url_for('teacher_dashboard'))

if __name__ == '__main__':
    init_db()
    init_quiz_questions()
    init_sample_data()
    fix_database_data_types()
    initialize_all_systems()
    app.run(debug=True)