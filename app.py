"""
Face Recognition Attendance System
Requirements: pip install flask flask-cors opencv-python face-recognition numpy pillow
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
app = Flask(__name__)
CORS(app)

import os
import json
import base64
import datetime
import numpy as np
import face_recognition
import cv2
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
import io

from flask import send_from_directory

# Storage files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

EMPLOYEES_FILE = os.path.join(BASE_DIR, "employees.json")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.json")
FACES_DIR = os.path.join(BASE_DIR, "face_data")
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FACES_DIR = os.path.join(BASE_DIR, "face_data")
os.makedirs(FACES_DIR, exist_ok=True)
print("BASE_DIR =", BASE_DIR)
print("INDEX EXISTS =", os.path.exists(os.path.join(BASE_DIR, "index.html")))

# ─── Load / Save Helpers ────────────────────────────────────────────────────

def load_employees():
    if os.path.exists(EMPLOYEES_FILE):
        with open(EMPLOYEES_FILE, "r") as f:
            return json.load(f)
    return {}

def save_employees(data):
    with open(EMPLOYEES_FILE, "w") as f:
        json.dump(data, f, indent=2)

def load_attendance():
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r") as f:
            return json.load(f)
    return []

def save_attendance(data):
    with open(ATTENDANCE_FILE, "w") as f:
        json.dump(data, f, indent=2)

def decode_image(base64_str):
    """Convert base64 image to numpy array for face_recognition."""
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]
    img_bytes = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return np.array(img)

def get_face_encoding(image_np):
    try:
        face_locations = face_recognition.face_locations(
            image_np,
            model="hog"
        )

        if len(face_locations) == 0:
           return None

        encodings = face_recognition.face_encodings(
            image_np,
            face_locations
        )

        if len(encodings) == 0:
            return None

        return encodings[0]

    except Exception as e:
        print("Encoding Error:", str(e))
        return None

def load_all_encodings():
    """Load saved face encodings for all employees."""
    employees = load_employees()
    known_encodings = []
    known_ids = []
    for emp_id, emp_data in employees.items():
        enc_path = os.path.join(FACES_DIR, f"{emp_id}.npy")
        if os.path.exists(enc_path):
            enc = np.load(enc_path)
            known_encodings.append(enc)
            known_ids.append(emp_id)
    return known_encodings, known_ids

# ─── API Routes ─────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")

@app.route("/api/recognize", methods=["POST"])
def recognize():
    data = request.json

    image_b64 = data.get("image")
    if not image_b64:
        return jsonify({"error": "No image provided"}), 400

    img_np = decode_image(image_b64)
    encoding = get_face_encoding(img_np)

    if encoding is None:
        return jsonify({"error": "No face detected"})

    known_encodings, known_ids = load_all_encodings()

    if not known_encodings:
        return jsonify({"known": False})

    matches = face_recognition.compare_faces(
        known_encodings,
        encoding,
        tolerance=0.5
    )
    face_distances = face_recognition.face_distance(
        known_encodings,
        encoding
    )

    if True in matches:
        best_idx = int(np.argmin(face_distances))
        if matches[best_idx]:
            emp_id = known_ids[best_idx]
            employees = load_employees()
            emp = employees.get(emp_id)
            return jsonify({
                "known": True,
                "employee": emp
            })

    return jsonify({"known": False})
    if not image_b64:
        return jsonify({"error": "No image provided"}), 400

    img_np = decode_image(image_b64)
    encoding = get_face_encoding(img_np)

    if encoding is None:
        return jsonify({"error": "No face detected"})

    known_encodings, known_ids = load_all_encodings()

    if not known_encodings:
        return jsonify({"known": False})

    matches = face_recognition.compare_faces(known_encodings, encoding, tolerance=0.5)
    face_distances = face_recognition.face_distance(known_encodings, encoding)

    if True in matches:
        best_idx = int(np.argmin(face_distances))
        if matches[best_idx]:
            emp_id = known_ids[best_idx]
            employees = load_employees()
            emp = employees.get(emp_id)
            return jsonify({"known": True, "employee": emp})

    return jsonify({"known": False})


@app.route("/api/register", methods=["POST"])
def register():

    data = request.json
    image_b64 = data.get("image")
    emp_id = data.get("employee_id", "").strip()
    name = data.get("name", "").strip()
    department = data.get("department", "").strip()

    print("Employee ID:", emp_id)

    img_np = decode_image(image_b64)
    encoding = get_face_encoding(img_np)

    print("Encoding Found:", encoding is not None)

    if encoding is None:
        return jsonify({"error": "No face detected"}), 400

    enc_file = os.path.join(FACES_DIR, f"{emp_id}.npy")
    np.save(enc_file, encoding)

    print("Saved File:", enc_file)
    print("File Exists:", os.path.exists(enc_file))

    employees = load_employees()

    now = datetime.datetime.now().strftime("%d %b %Y, %I:%M %p")

    employees[emp_id] = {
        "employee_id": emp_id,
        "name": name,
        "department": department,
        "registered_at": now
    }

    save_employees(employees)

    return jsonify({
        "success": True,
        "message": "Registration completed successfully!",
        "employee": employees[emp_id]
    })


@app.route("/api/attendance", methods=["POST"])
def mark_attendance():
    """Mark attendance for a recognized employee."""
    data = request.json
    emp_id = data.get("employee_id")
    if not emp_id:
        return jsonify({"error": "Employee ID required"}), 400

    employees = load_employees()
    emp = employees.get(emp_id)
    if not emp:
        return jsonify({"error": "Employee not found"}), 404

    attendance = load_attendance()
    now = datetime.datetime.now()
    today = now.strftime("%Y-%m-%d")

    # Check already marked today
    already = any(
        r["employee_id"] == emp_id and r["date"] == today
        for r in attendance
    )

    if already:
        return jsonify({"already_marked": True, "employee": emp})

    record = {
        "employee_id": emp_id,
        "name": emp["name"],
        "department": emp["department"],
        "date": today,
        "time": now.strftime("%I:%M %p"),
        "datetime_display": now.strftime("%d %b %Y, %I:%M %p")
    }
    attendance.append(record)
    save_attendance(attendance)

    return jsonify({"success": True, "record": record, "employee": emp})


@app.route("/api/attendance/list", methods=["GET"])
def get_attendance():
    """Get all attendance records."""
    attendance = load_attendance()
    return jsonify({"records": attendance})


@app.route("/api/employees", methods=["GET"])
def get_employees():
    """Get all registered employees."""
    employees = load_employees()
    return jsonify({"employees": list(employees.values())})


if __name__ == "__main__":
    print("=" * 50)
    print("  Face Recognition Attendance System")
    print("  Running at: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, port=5000)