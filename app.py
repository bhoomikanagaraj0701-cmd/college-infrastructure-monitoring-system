import os
import atexit
import sqlite3
import uuid
import json
import base64
import urllib.request
import urllib.error
from functools import wraps
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from werkzeug.security import generate_password_hash, check_password_hash
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from apscheduler.schedulers.background import BackgroundScheduler
import cv2
import numpy as np

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'college_infra_secret_key_2026')

# Admin credentials read from environment/config with hashed password storage
app.config['ADMIN_USERNAME'] = os.environ.get('ADMIN_USERNAME', 'admin')
_default_admin_password = os.environ.get('ADMIN_PASSWORD', 'admin123')
app.config['ADMIN_PASSWORD_HASH'] = os.environ.get(
    'ADMIN_PASSWORD_HASH',
    generate_password_hash(_default_admin_password)
)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, 'infrastructure.db')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
PROCESSED_FOLDER = os.path.join(BASE_DIR, 'static', 'processed')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

IST_TZ = ZoneInfo('Asia/Kolkata')

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

VALID_COMPLAINT_TYPES = [
    'Infrastructure & Furniture',
    'Electrical & Lighting',
    'Plumbing & Water',
    'Building & Civil',
    'Safety & Security',
    'Other'
]
VALID_ASSETS = [
    'Chair', 'Desk', 'Fan', 'Light', 'Wall',
    'Door', 'Window', 'Tap', 'Washbasin', 'Other'
]
VALID_SEVERITIES = ['Minor', 'Moderate', 'Severe']
VALID_STATUSES = ['Submitted', 'Assigned', 'In Progress', 'Resolved']

scheduler = BackgroundScheduler(timezone=IST_TZ)
LAST_CHECK_TIME = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_damage_severity(image_path):
    """Use local Ollama vision model to estimate infrastructure damage."""

    try:
        # Read the original colour image
        # Resize image before sending it to AI
        image = cv2.imread(image_path)

        if image is None:
            raise ValueError("Could not read uploaded image.")

        height, width = image.shape[:2]
        max_size = 640

        if max(height, width) > max_size:
            scale = max_size / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)

            image = cv2.resize(
                image,
                (new_width, new_height),
                interpolation=cv2.INTER_AREA
            )

        success, encoded_image = cv2.imencode(
            ".jpg",
            image,
            [int(cv2.IMWRITE_JPEG_QUALITY), 75]
        )

        if not success:
            raise ValueError("Could not compress image.")

        image_data = base64.b64encode(
            encoded_image.tobytes()
        ).decode("utf-8")

        prompt = """
Inspect this campus infrastructure image.
Classify visible damage as Minor, Moderate, or Severe.

Minor: Small scratches or surface cracks.
Moderate: Noticeable cracks, leakage, or broken fixtures.
Severe: Major structural damage, exposed wiring, or dangerous broken glass.

If unclear or not infrastructure damage, use Manual Inspection Required.

Return only JSON:
{"severity":"Minor","reason":"Short explanation"}
"""

        payload = {
            "model": "qwen2.5vl:3b",
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_data]
                }
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.1
            }
        }

        data = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        ai_result = json.loads(
            result["message"]["content"]
        )

        severity = ai_result.get("severity", "").strip()
        reason = ai_result.get("reason", "No explanation provided.")

        allowed_results = [
            "Minor",
            "Moderate",
            "Severe",
            "Manual Inspection Required"
        ]

        if severity not in allowed_results:
            raise ValueError("AI returned an invalid severity.")

        return severity, reason

    except Exception as e:
        raise RuntimeError(
            f"AI image analysis failed: {str(e)}"
        )



def get_db_connection():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def current_ist_str():
    return datetime.now(IST_TZ).strftime('%Y-%m-%d %H:%M:%S')


def init_db():
    """Initialize tables and safely apply missing column migrations without deleting data."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT,
            student_email TEXT,
            complaint_type TEXT,
            asset_type TEXT NOT NULL,
            building TEXT NOT NULL,
            floor TEXT NOT NULL,
            room_number TEXT NOT NULL,
            description TEXT NOT NULL,
            severity TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Submitted',
            original_image TEXT NOT NULL,
            processed_image TEXT NOT NULL,
            deadline TEXT,
            is_overdue INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT
        )
    ''')

    # Safe ALTER TABLE migrations: run only if the column is missing
    cursor.execute("PRAGMA table_info(complaints)")
    existing_columns = {row['name'] for row in cursor.fetchall()}

    migration_columns = {
        'student_name': 'TEXT',
        'student_email': 'TEXT',
        'complaint_type': 'TEXT',
        'deadline': 'TEXT',
        'is_overdue': 'INTEGER NOT NULL DEFAULT 0',
        'updated_at': 'TEXT',
    }
    for col_name, col_def in migration_columns.items():
        if col_name not in existing_columns:
            cursor.execute(f"ALTER TABLE complaints ADD COLUMN {col_name} {col_def}")

    # Create notifications table for overdue alerts & history
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint_id INTEGER NOT NULL,
            asset_type TEXT NOT NULL,
            location TEXT NOT NULL,
            deadline TEXT NOT NULL,
            complaint_status TEXT NOT NULL,
            message TEXT NOT NULL,
            is_read INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
    ''')

    conn.commit()
    conn.close()


# ============================================================================
# Role-Based Access Control Decorators
# ============================================================================

def student_required(f):
    """Protect student routes; requires session['role'] == 'student'."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if session.get('role') != 'student' or not session.get('student_email'):
            flash("Please log in with your Student Name and Email to access the Student Dashboard.", "error")
            return redirect(url_for('student_login'))
        return f(*args, **kwargs)
    return decorated_function


def admin_required(f):
    """Protect all /admin routes and admin POST actions; requires session['role'] == 'admin'."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if session.get('role') != 'admin':
            flash("Admin authentication required. Please log in as an administrator.", "error")
            return redirect(url_for('admin_login'))
        return f(*args, **kwargs)
    return decorated_function


# ============================================================================
# Deadline & Overdue Reminder Logic (Asia/Kolkata)
# ============================================================================

def parse_ist_deadline(deadline_str):
    """Parse stored deadline string (YYYY-MM-DDTHH:MM or YYYY-MM-DD HH:MM[:SS]) as Asia/Kolkata datetime."""
    if not deadline_str:
        return None
    cleaned = deadline_str.strip()
    for fmt in ('%Y-%m-%dT%H:%M', '%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y-%m-%dT%H:%M:%S'):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=IST_TZ)
        except ValueError:
            continue
    return None


@app.template_filter('format_deadline')
def format_deadline_display(deadline_str):
    """Format deadline string cleanly with IST label."""
    dt = parse_ist_deadline(deadline_str)
    if dt is None:
        return 'Not Set'
    return dt.strftime('%d %b %Y, %I:%M %p IST')


def check_overdue_complaints():
    """
    Background & on-load reminder check (Asia/Kolkata timezone).
    Marks unresolved complaints past their deadline as overdue and generates
    one notification per overdue complaint & deadline (no duplicates).
    """
    global LAST_CHECK_TIME
    now_ist = datetime.now(IST_TZ)
    now_display = now_ist.strftime('%d %b %Y, %I:%M:%S %p IST')
    LAST_CHECK_TIME = now_display

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute('''
        SELECT id, asset_type, building, floor, room_number, status, deadline, is_overdue
        FROM complaints
        WHERE deadline IS NOT NULL AND deadline != '' AND status != 'Resolved'
    ''')
    rows = cursor.fetchall()

    newly_alerted = 0
    for row in rows:
        deadline_dt = parse_ist_deadline(row['deadline'])
        if deadline_dt is None:
            continue

        if now_ist > deadline_dt:
            if row['is_overdue'] != 1:
                cursor.execute("UPDATE complaints SET is_overdue = 1 WHERE id = ?", (row['id'],))

            # Avoid generating duplicate notifications for the same overdue complaint & deadline
            cursor.execute(
                "SELECT id FROM notifications WHERE complaint_id = ? AND deadline = ?",
                (row['id'], row['deadline'])
            )
            if cursor.fetchone() is None:
                location = f"{row['building']}, {row['floor']}, Room {row['room_number']}"
                formatted_dl = format_deadline_display(row['deadline'])
                message = (
                    f"Ticket #{row['id']} ({row['asset_type']}) at {location} "
                    f"exceeded maintenance deadline ({formatted_dl})."
                )
                cursor.execute('''
                    INSERT INTO notifications (
                        complaint_id, asset_type, location, deadline,
                        complaint_status, message, is_read, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                ''', (
                    row['id'],
                    row['asset_type'],
                    location,
                    row['deadline'],
                    row['status'],
                    message,
                    now_display
                ))
                newly_alerted += 1

    conn.commit()
    conn.close()
    return newly_alerted


def start_scheduler():
    """Start APScheduler background job checking complaints every 1 minute in Asia/Kolkata."""
    if not scheduler.running:
        scheduler.add_job(
            func=check_overdue_complaints,
            trigger='interval',
            minutes=1,
            id='overdue_reminder_job',
            replace_existing=True
        )
        scheduler.start()
        atexit.register(lambda: scheduler.shutdown(wait=False) if scheduler.running else None)
    check_overdue_complaints()


# ============================================================================
# OpenCV Image Preprocessing Pipeline
# ============================================================================

def process_image_opencv(input_path, output_path, max_dim=800):
    """
    OpenCV Preprocessing Pipeline:
    1. Read input image into NumPy array.
    2. Resize while preserving aspect ratio (max dimension = 800px).
    3. Convert BGR color space to Grayscale.
    4. Save the preprocessed image.

    Explicit Note: This pipeline performs deterministic image preprocessing
    (resizing & grayscale conversion) for standardized record-keeping,
    not trained AI damage classification.
    """
    img_array = np.fromfile(input_path, dtype=np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("OpenCV could not decode the image file.")

    orig_h, orig_w = image.shape[:2]

    if orig_w > orig_h:
        if orig_w > max_dim:
            new_w = max_dim
            new_h = int(orig_h * (max_dim / float(orig_w)))
        else:
            new_w, new_h = orig_w, orig_h
    else:
        if orig_h > max_dim:
            new_h = max_dim
            new_w = int(orig_w * (max_dim / float(orig_h)))
        else:
            new_w, new_h = orig_w, orig_h

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    success, encoded_img = cv2.imencode('.jpg', grayscale, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not success:
        raise ValueError("Failed to encode preprocessed image.")

    with open(output_path, 'wb') as f:
        f.write(encoded_img.tobytes())

    return {
        'orig_dimensions': f"{orig_w}x{orig_h}",
        'new_dimensions': f"{new_w}x{new_h}",
        'channels': 1,
        'mode': 'Grayscale'
    }


# ============================================================================
# Public Portal Home & Authentication Routes
# ============================================================================

@app.route('/')
def index():
    """Portal landing page with role-aware pill buttons and Welcome card."""
    return render_template('index.html')


@app.route('/student/login', methods=['GET', 'POST'])
def student_login():
    """
    PROTOTYPE STUDENT LOGIN (Name + Email, no password).
    Note: This is a prototype login for demonstration purposes and should be upgraded
    for production (for example, by adding a dedicated `users` table with password
    hashing, email verification, and session hardening).
    """
    if session.get('role') == 'student' and session.get('student_email'):
        return redirect(url_for('student_dashboard'))

    if request.method == 'POST':
        student_name = request.form.get('student_name', '').strip()
        student_email = request.form.get('student_email', '').strip().lower()

        if not student_name or not student_email or '@' not in student_email:
            flash("Please enter both your full name and a valid college email address.", "error")
            return redirect(url_for('student_login'))

        # Clear any existing session (e.g., admin) and establish student role
        session.clear()
        session['role'] = 'student'
        session['student_name'] = student_name
        session['student_email'] = student_email

        flash(f"Welcome, {student_name}! You are signed in to the Student Dashboard.", "success")
        return redirect(url_for('student_dashboard'))

    return render_template('student_login.html')


@app.route('/student/logout')
def student_logout():
    session.clear()
    flash("You have been logged out of the Student Dashboard.", "info")
    return redirect(url_for('index'))


@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    """Admin authentication using hashed password stored in app config / environment."""
    if session.get('role') == 'admin':
        return redirect(url_for('admin_dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        if (
            username == app.config['ADMIN_USERNAME']
            and check_password_hash(app.config['ADMIN_PASSWORD_HASH'], password)
        ):
            session.clear()
            session['role'] = 'admin'
            session['admin_user'] = username
            flash("Admin login successful.", "success")
            return redirect(url_for('admin_dashboard'))

        flash("Invalid administrator username or password.", "error")
        return redirect(url_for('admin_login'))

    return render_template('admin_login.html')


@app.route('/admin/logout')
def admin_logout():
    session.clear()
    flash("You have been logged out of the Admin Dashboard.", "info")
    return redirect(url_for('index'))


# ============================================================================
# Student Dashboard & Submission Routes
# ============================================================================

@app.route('/student', methods=['GET', 'POST'])
@student_required
def student_dashboard():
    student_name = session.get('student_name', '')
    student_email = session.get('student_email', '')

    if request.method == 'POST':
        form_name = request.form.get('student_name', student_name).strip() or student_name
        # Always bind submission to the logged-in student's email so My Complaints stays accurate
        form_email = student_email
        complaint_type = request.form.get('complaint_type', '').strip()
        asset_type = request.form.get('asset_type', '').strip()
        
        building = request.form.get('building', '').strip()
        floor = request.form.get('floor', '').strip()
        room_number = request.form.get('room_number', '').strip()
        description = request.form.get('description', '').strip()

        if not all([form_name, form_email, complaint_type, asset_type, building, floor, room_number, description]):
            flash("All fields are required. Please complete the entire complaint form.", "error")
            return redirect(url_for('student_dashboard'))

        if complaint_type not in VALID_COMPLAINT_TYPES:
            flash("Please select a valid complaint type.", "error")
            return redirect(url_for('student_dashboard'))

        if asset_type not in VALID_ASSETS:
            flash("Please select a valid asset category from the list.", "error")
            return redirect(url_for('student_dashboard'))

       
        file = request.files.get('photograph')
        if not file or file.filename == '':
            flash("A photograph of the infrastructure issue is required.", "error")
            return redirect(url_for('student_dashboard'))

        if not allowed_file(file.filename):
            flash("Invalid image format. Allowed formats: PNG, JPG, JPEG, WEBP, BMP.", "error")
            return redirect(url_for('student_dashboard'))

        try:
            file_token = uuid.uuid4().hex[:12]
            ext = file.filename.rsplit('.', 1)[1].lower()
            original_filename = f"orig_{file_token}.{ext}"
            processed_filename = f"proc_{file_token}.jpg"

            original_path = os.path.join(UPLOAD_FOLDER, original_filename)
            processed_path = os.path.join(PROCESSED_FOLDER, processed_filename)

            file.save(original_path)
            proc_info = process_image_opencv(original_path, processed_path)
            severity, ai_reason = predict_damage_severity(original_path)
            now_str = current_ist_str()
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO complaints (
                    student_name, student_email, complaint_type,
                    asset_type, building, floor, room_number,
                    description, severity, status, original_image, processed_image,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'Submitted', ?, ?, ?)
            ''',(
                   form_name, form_email, complaint_type,
                   asset_type, building, floor, room_number,
                   description, severity, original_filename,
                   processed_filename, now_str
                ))
            complaint_id = cursor.lastrowid
            conn.commit()
            conn.close()
            flash(
                 f"Ticket #{complaint_id} submitted successfully! "
                 f"AI Detected Severity: {severity}. "
                 f"Reason: {ai_reason}",
                 "success"
            )
            return redirect(url_for('student_dashboard'))

        except Exception as e:
            flash(f"Error processing complaint: {str(e)}", "error")
            return redirect(url_for('student_dashboard'))

    # GET: Load student's own complaints & stats + optional Ticket ID tracking
    track_id_raw = request.args.get('track_id', '').strip()
    tracked_ticket = None
    track_error = None

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM complaints WHERE LOWER(student_email) = LOWER(?) ORDER BY id DESC",
        (student_email,)
    )
    my_complaints = cursor.fetchall()

    total_count = len(my_complaints)
    pending_count = sum(1 for c in my_complaints if c['status'] != 'Resolved')
    in_progress_count = sum(1 for c in my_complaints if c['status'] == 'In Progress')
    resolved_count = sum(1 for c in my_complaints if c['status'] == 'Resolved')

    if track_id_raw:
        clean_id = track_id_raw.lstrip('#').strip()
        if clean_id.isdigit():
            cursor.execute('''
                SELECT id, complaint_type, asset_type, building, floor, room_number,
                       severity, status, deadline, is_overdue, created_at, updated_at
                FROM complaints WHERE id = ?
            ''', (int(clean_id),))
            tracked_ticket = cursor.fetchone()
            if tracked_ticket is None:
                track_error = f"No complaint found with Ticket #{clean_id}."
        else:
            track_error = "Please enter a valid numeric Ticket ID (e.g., 5)."

    conn.close()

    stats = {
        'total': total_count,
        'pending': pending_count,
        'in_progress': in_progress_count,
        'resolved': resolved_count,
    }

    return render_template(
        'student_dashboard.html',
        student_name=student_name,
        student_email=student_email,
        stats=stats,
        complaints=my_complaints,
        complaint_types=VALID_COMPLAINT_TYPES,
        assets=VALID_ASSETS,
        severities=VALID_SEVERITIES,
        track_id=track_id_raw,
        tracked_ticket=tracked_ticket,
        track_error=track_error
    )


# ============================================================================
# Admin Dashboard & Protected Admin Action Routes
# ============================================================================

@app.route('/dashboard')
@admin_required
def dashboard():
    """Legacy dashboard path redirected safely to /admin."""
    return redirect(url_for('admin_dashboard'))


@app.route('/admin')
@admin_required
def admin_dashboard():
    # Run overdue check whenever the admin dashboard loads (logs 1 notification per overdue complaint)
    check_overdue_complaints()

    view_filter = request.args.get('view', 'all').lower()
    if view_filter not in ('all', 'pending', 'overdue', 'resolved'):
        view_filter = 'all'

    status_filter = request.args.get('status', 'All')
    category_filter = request.args.get('category', 'All')
    severity_filter = request.args.get('severity', 'All')

    conn = get_db_connection()
    cursor = conn.cursor()

    # Summary stat metrics
    cursor.execute("SELECT COUNT(*) FROM complaints")
    total_complaints = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM complaints WHERE status != 'Resolved'")
    pending_complaints = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM complaints WHERE status = 'In Progress'")
    in_progress_complaints = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM complaints WHERE status = 'Resolved'")
    resolved_complaints = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM complaints WHERE is_overdue = 1 AND status != 'Resolved'")
    overdue_count = cursor.fetchone()[0]

    # Overdue complaints list for dedicated Overdue section
    cursor.execute('''
        SELECT * FROM complaints
        WHERE is_overdue = 1 AND status != 'Resolved'
        ORDER BY deadline ASC, id DESC
    ''')
    overdue_complaints = cursor.fetchall()

    # Main filtered complaints query
    query = "SELECT * FROM complaints WHERE 1=1"
    params = []

    if view_filter == 'pending':
        query += " AND status != 'Resolved'"
    elif view_filter == 'overdue':
        query += " AND is_overdue = 1 AND status != 'Resolved'"
    elif view_filter == 'resolved':
        query += " AND status = 'Resolved'"

    if status_filter != 'All' and status_filter in VALID_STATUSES:
        query += " AND status = ?"
        params.append(status_filter)

    if category_filter != 'All' and category_filter in VALID_ASSETS:
        query += " AND asset_type = ?"
        params.append(category_filter)

    if severity_filter != 'All' and severity_filter in VALID_SEVERITIES:
        query += " AND severity = ?"
        params.append(severity_filter)

    query += " ORDER BY is_overdue DESC, id DESC"
    cursor.execute(query, params)
    complaints = cursor.fetchall()

    # Fetch notifications (preserving history & showing live status)
    cursor.execute('''
        SELECT
            n.id,
            n.complaint_id,
            n.asset_type,
            n.location,
            n.deadline,
            COALESCE(c.status, n.complaint_status) AS current_status,
            n.message,
            n.is_read,
            n.created_at
        FROM notifications n
        LEFT JOIN complaints c ON n.complaint_id = c.id
        ORDER BY n.is_read ASC, n.id DESC
    ''')
    notifications = cursor.fetchall()

    cursor.execute("SELECT COUNT(*) FROM notifications WHERE is_read = 0")
    unread_count = cursor.fetchone()[0]

    conn.close()

    metrics = {
        'total': total_complaints,
        'pending': pending_complaints,
        'in_progress': in_progress_complaints,
        'resolved': resolved_complaints,
        'overdue': overdue_count,
    }

    now_ist = datetime.now(IST_TZ)

    return render_template(
        'dashboard.html',
        admin_user=session.get('admin_user', 'admin'),
        complaints=complaints,
        overdue_complaints=overdue_complaints,
        metrics=metrics,
        view_filter=view_filter,
        status_filter=status_filter,
        category_filter=category_filter,
        severity_filter=severity_filter,
        valid_statuses=VALID_STATUSES,
        valid_assets=VALID_ASSETS,
        valid_severities=VALID_SEVERITIES,
        notifications=notifications,
        unread_count=unread_count,
        last_check_time=LAST_CHECK_TIME or 'Pending first check',
        now_ist_display=now_ist.strftime('%d %b %Y, %I:%M %p IST')
    )


@app.route('/admin/set_deadline/<int:complaint_id>', methods=['POST'])
@app.route('/set_deadline/<int:complaint_id>', methods=['POST'])
@admin_required
def set_deadline(complaint_id):
    deadline_val = request.form.get('deadline', '').strip()
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT id, status FROM complaints WHERE id = ?", (complaint_id,))
    complaint = cursor.fetchone()
    if not complaint:
        conn.close()
        flash(f"Complaint #{complaint_id} not found.", "error")
        return redirect(url_for('admin_dashboard'))

    now_str = current_ist_str()

    if not deadline_val:
        cursor.execute(
            "UPDATE complaints SET deadline = NULL, is_overdue = 0, updated_at = ? WHERE id = ?",
            (now_str, complaint_id)
        )
        conn.commit()
        conn.close()
        flash(f"Maintenance deadline cleared for Ticket #{complaint_id}.", "info")
        return redirect(request.referrer or url_for('admin_dashboard'))

    parsed_dt = parse_ist_deadline(deadline_val)
    if parsed_dt is None:
        conn.close()
        flash("Invalid deadline date/time format.", "error")
        return redirect(request.referrer or url_for('admin_dashboard'))

    normalized_deadline = parsed_dt.strftime('%Y-%m-%dT%H:%M')
    cursor.execute(
        "UPDATE complaints SET deadline = ?, is_overdue = 0, updated_at = ? WHERE id = ?",
        (normalized_deadline, now_str, complaint_id)
    )
    conn.commit()
    conn.close()

    flash(
        f"Maintenance deadline for Ticket #{complaint_id} set to {format_deadline_display(normalized_deadline)}.",
        "success"
    )
    return redirect(request.referrer or url_for('admin_dashboard'))


@app.route('/admin/check_reminders', methods=['POST'])
@app.route('/check_reminders', methods=['POST'])
@admin_required
def trigger_reminder_check():
    newly_alerted = check_overdue_complaints()
    if newly_alerted > 0:
        flash(f"Reminder check completed (IST): {newly_alerted} new overdue alert(s) generated.", "error")
    else:
        flash("Reminder check completed (Asia/Kolkata): No new overdue complaints found.", "info")
    return redirect(request.referrer or url_for('admin_dashboard'))


@app.route('/admin/notifications/read/<int:notification_id>', methods=['POST'])
@app.route('/notifications/read/<int:notification_id>', methods=['POST'])
@admin_required
def mark_notification_read(notification_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE notifications SET is_read = 1 WHERE id = ?", (notification_id,))
    conn.commit()
    conn.close()

    if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        return jsonify({'success': True})

    return redirect(request.referrer or url_for('admin_dashboard'))


@app.route('/admin/notifications/read_all', methods=['POST'])
@app.route('/notifications/read_all', methods=['POST'])
@admin_required
def mark_all_notifications_read():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE notifications SET is_read = 1 WHERE is_read = 0")
    conn.commit()
    conn.close()

    if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        return jsonify({'success': True})

    flash("All notifications marked as read.", "info")
    return redirect(request.referrer or url_for('admin_dashboard'))


@app.route('/api/notifications')
@admin_required
def api_notifications():
    """Lightweight endpoint for refreshing unread notification count (Admin only)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM notifications WHERE is_read = 0")
    unread_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM complaints WHERE is_overdue = 1 AND status != 'Resolved'")
    overdue_count = cursor.fetchone()[0]
    conn.close()
    return jsonify({
        'unread_count': unread_count,
        'overdue_count': overdue_count,
        'last_check_time': LAST_CHECK_TIME
    })


@app.route('/admin/update_status/<int:complaint_id>', methods=['POST'])
@app.route('/update_status/<int:complaint_id>', methods=['POST'])
@admin_required
def update_status(complaint_id):
    new_status = request.form.get('status')
    if new_status in VALID_STATUSES:
        now_str = current_ist_str()
        conn = get_db_connection()
        cursor = conn.cursor()
        if new_status == 'Resolved':
            cursor.execute(
                "UPDATE complaints SET status = ?, is_overdue = 0, updated_at = ? WHERE id = ?",
                (new_status, now_str, complaint_id)
            )
            cursor.execute(
                "UPDATE notifications SET complaint_status = 'Resolved' WHERE complaint_id = ?",
                (complaint_id,)
            )
        else:
            cursor.execute(
                "UPDATE complaints SET status = ?, updated_at = ? WHERE id = ?",
                (new_status, now_str, complaint_id)
            )
            cursor.execute(
                "UPDATE notifications SET complaint_status = ? WHERE complaint_id = ?",
                (new_status, complaint_id)
            )
        conn.commit()
        conn.close()
        flash(f"Complaint #{complaint_id} status updated to '{new_status}'.", "info")
    else:
        flash("Invalid status selected.", "error")

    return redirect(request.referrer or url_for('admin_dashboard'))


@app.route('/admin/delete/<int:complaint_id>', methods=['POST'])
@app.route('/delete/<int:complaint_id>', methods=['POST'])
@admin_required
def delete_complaint(complaint_id):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT original_image, processed_image FROM complaints WHERE id = ?", (complaint_id,))
    complaint = cursor.fetchone()

    if complaint:
        orig_img = complaint['original_image']
        if orig_img:
            orig_path = os.path.join(UPLOAD_FOLDER, orig_img)
            if os.path.exists(orig_path):
                try:
                    os.remove(orig_path)
                except OSError:
                    pass

        proc_img = complaint['processed_image']
        if proc_img:
            proc_path = os.path.join(PROCESSED_FOLDER, proc_img)
            if os.path.exists(proc_path):
                try:
                    os.remove(proc_path)
                except OSError:
                    pass

        cursor.execute("DELETE FROM complaints WHERE id = ?", (complaint_id,))
        conn.commit()
        flash(f"Complaint #{complaint_id} deleted successfully.", "info")
    else:
        flash(f"Complaint #{complaint_id} not found.", "error")

    conn.close()
    return redirect(url_for('admin_dashboard'))


# Ensure database tables & safe column migrations are ready on import
init_db()

if __name__ == '__main__':
    debug_mode = True
    if not debug_mode or os.environ.get('WERKZEUG_RUN_MAIN') == 'true':
        start_scheduler()
    app.run(debug=debug_mode, host='127.0.0.1', port=5000)
