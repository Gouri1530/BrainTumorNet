# ================================
# Brain Tumor Detection - app.py
# ================================
import os
import numpy as np
import cv2
import sqlite3
from flask import (Flask, request, render_template,
                   redirect, url_for, jsonify, session)
from tensorflow.keras.models import load_model
import tensorflow as tf

app = Flask(__name__)
app.secret_key = "brainscan_secret_2024"

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# --------------------------------
# Load Model
# --------------------------------
try:
    model = load_model("model/best_brain_tumor_model.h5")
    print("✅ Loaded: best_brain_tumor_model.h5")
except:
    try:
        model = load_model("model/brain_tumor_model.h5")
        print("✅ Loaded: brain_tumor_model.h5")
    except Exception as e:
        print(f"❌ Model load failed: {e}")
        model = None

# --------------------------------
# Database
# --------------------------------
def connect_db():
    return sqlite3.connect("patients.db")

# --------------------------------
# MRI Validation — FIXED
# Brain MRI images have dark background but bright brain region
# Relaxed thresholds so real MRI images pass
# --------------------------------
def is_valid_mri(filepath):
    try:
        img = cv2.imread(filepath)
        if img is None:
            return False, "Image could not be loaded."

        img_h, img_w = img.shape[:2]
        if img_h < 50 or img_w < 50:
            return False, "Image is too small. Please upload a valid Brain MRI scan."

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        total = img_h * img_w

        # Check 1: Must have some dark pixels (MRI background)
        dark_ratio = np.sum(gray < 50) / total
        if dark_ratio < 0.10:
            return False, "Invalid image! Please upload a Brain MRI scan only."

        # Check 2: Grayscale check — colored images (saturation too high)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        avg_sat = np.mean(hsv[:, :, 1])
        if avg_sat > 60:
            return False, "Invalid image! Brain MRI scans are grayscale. Please upload a valid MRI scan."

        # Check 3: Must have some bright pixels (brain tissue)
        bright_ratio = np.sum(gray > 80) / total
        if bright_ratio < 0.03:
            return False, "Invalid image! No brain tissue detected."

        return True, "Valid MRI"

    except Exception as e:
        return False, f"Validation error: {str(e)}"

# --------------------------------
# Location Detection — FIXED
# Uses brightest region in brain area (not full image)
# --------------------------------
def get_tumor_location(filepath):
    try:
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return "Unknown"

        h, w = img.shape

        # Crop to brain region (remove outer 10% border — mostly black)
        margin_h = int(h * 0.10)
        margin_w = int(w * 0.10)
        brain = img[margin_h:h-margin_h, margin_w:w-margin_w]

        # Resize to standard
        brain = cv2.resize(brain, (256, 256))

        # CLAHE to enhance contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        brain = clahe.apply(brain)

        # Threshold — find bright regions (tumor appears bright)
        _, thresh = cv2.threshold(brain, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphology to clean noise
        kernel = np.ones((7,7), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  kernel)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return "Center"

        # Filter contours — not too large (whole brain) and not too small (noise)
        valid = [c for c in contours
                 if 256*256*0.01 < cv2.contourArea(c) < 256*256*0.75]

        if not valid:
            # Use top 3 by area
            valid = sorted(contours, key=cv2.contourArea, reverse=True)[:3]

        # Pick the brightest contour region
        best = None
        best_brightness = 0
        for cnt in valid:
            mask = np.zeros_like(brain)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            mean_val = cv2.mean(brain, mask=mask)[0]
            if mean_val > best_brightness:
                best_brightness = mean_val
                best = cnt

        if best is None:
            return "Center"

        x, y, bw, bh = cv2.boundingRect(best)
        cx = x + bw // 2
        cy = y + bh // 2

        # Divide into 3x3 grid
        if cx < 256 * 0.33:
            horizontal = "Left"
        elif cx > 256 * 0.66:
            horizontal = "Right"
        else:
            horizontal = "Center"

        if cy < 256 * 0.33:
            vertical = "Top"
        elif cy > 256 * 0.66:
            vertical = "Bottom"
        else:
            vertical = "Middle"

        if vertical == "Middle" and horizontal == "Center":
            return "Center"
        elif vertical == "Middle":
            return horizontal
        elif horizontal == "Center":
            return vertical
        else:
            return f"{vertical}-{horizontal}"

    except Exception as e:
        print(f"Location error: {e}")
        return "Center"

# ================================
# ROUTES
# ================================

@app.route("/")
def home():
    return redirect(url_for("doctor_login_page"))

@app.route("/login_page")
def doctor_login_page():
    return render_template("login.html", error=None)

@app.route("/doctor_login", methods=["POST"])
def doctor_login():
    username = request.form["username"]
    password = request.form["password"]
    conn   = connect_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM doctors WHERE username=? AND password=?", (username, password))
    doctor = cursor.fetchone()
    conn.close()
    if doctor:
        session["doctor_id"]   = doctor[0]
        session["doctor_name"] = doctor[1]
        return redirect(url_for("patient_page"))
    return render_template("login.html", error="Invalid username or password!")

@app.route("/patient_page")
def patient_page():
    if "doctor_id" not in session:
        return redirect(url_for("doctor_login_page"))
    return render_template("patient.html", doctor_name=session.get("doctor_name", "Doctor"))

@app.route("/check_patient")
def check_patient():
    email   = request.args.get("email", "").strip()
    contact = request.args.get("contact", "").strip()
    aadhaar = request.args.get("aadhaar", "").strip()

    if not email and not contact and not aadhaar:
        return jsonify({"found": False})

    conn   = connect_db()
    cursor = conn.cursor()
    p = None

    if email:
        cursor.execute(
            "SELECT id, name, age, gender, blood_group FROM patients WHERE email=?",
            (email,)
        )
        p = cursor.fetchone()

    if not p and contact:
        cursor.execute(
            "SELECT id, name, age, gender, blood_group FROM patients WHERE contact=?",
            (contact,)
        )
        p = cursor.fetchone()

    if not p and aadhaar:
        cursor.execute(
            "SELECT id, name, age, gender, blood_group FROM patients WHERE aadhaar=?",
            (aadhaar,)
        )
        p = cursor.fetchone()

    conn.close()

    if p:
        return jsonify({
            "found":       True,
            "id":          p[0],
            "name":        p[1],
            "age":         p[2],
            "gender":      p[3],
            "blood_group": p[4] if p[4] else "N/A"
        })
    return jsonify({"found": False})


@app.route('/register_patient', methods=['POST'])
def register_patient():
    try:
        name = request.form['name']
        age = request.form['age']
        gender = request.form['gender']
        contact = request.form['reg_contact']   # ✅ FIXED
        blood = request.form['blood_group']     # ✅ FIXED
        email = request.form.get('email', '')
        aadhaar = request.form.get('aadhaar', '')

        conn = connect_db()   # ✅ SAME DB
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO patients (name, age, gender, contact, blood_group, email, aadhaar)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (name, age, gender, contact, blood, email, aadhaar))

        conn.commit()
        conn.close()

        # ✅ redirect to test page
        return redirect(url_for(
    'test_page',
    patient_name=name,
    patient_age=age
))

    except Exception as e:
        return f"Error: {str(e)}"

@app.route("/test_page")
def test_page():
    if "doctor_id" not in session:
        return redirect(url_for("doctor_login_page"))
    return render_template("test.html", doctor_name=session.get("doctor_name", "Doctor"))

# --------------------------------
# Predict
# --------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Check model
        if model is None:
            return jsonify({"error": "Model not loaded. Train the model first."})

        # Check uploaded file
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded!"})

        file = request.files["file"]

        if file.filename == "":
            return jsonify({"error": "No image selected!"})

        # Allow only image formats
        if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
            return jsonify({"error": "Only JPG/PNG images allowed!"})

        # Save uploaded file
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        # 🔥 MRI Validation — SUPER STRICT
        is_valid, msg = is_valid_mri(filepath)

        if not is_valid:
            os.remove(filepath)
            return jsonify({"error": msg})

        # Read image
        img = cv2.imread(filepath)

        if img is None:
            os.remove(filepath)
            return jsonify({"error": "Image could not be loaded!"})

        # Resize image based on model input size
        img_size = model.input_shape[1] if model.input_shape[1] else 224
        img_resized = cv2.resize(img, (img_size, img_size))

        # Preprocess for CNN model
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb / 255.0
        img_input = np.reshape(img_norm, (1, img_size, img_size, 3))

        # Prediction
        prediction = model.predict(img_input)

        classes = [
            "Glioma Tumor",
            "Meningioma Tumor",
            "No Tumor",
            "Pituitary Tumor"
        ]

        predicted_index = int(np.argmax(prediction))
        predicted_class = classes[predicted_index]
        confidence = float(np.max(prediction)) * 100

        # Tumor location
        if predicted_class == "No Tumor":
            location = "N/A"
        else:
            location = get_tumor_location(filepath)

        # Delete uploaded file after use
        os.remove(filepath)

        # Final JSON Response
        return jsonify({
            "tumor_type": predicted_class,
            "confidence": f"{confidence:.2f}%",
            "location": location
        })

    except Exception as e:
        return jsonify({"error": f"Internal Server Error: {str(e)}"})

# --------------------------------
# Report Routes
# --------------------------------
@app.route("/report_page")
def report_page():
    if "doctor_id" not in session:
        return redirect(url_for("doctor_login_page"))

    tumor_type   = request.args.get("type", "")
    confidence   = request.args.get("confidence", "")
    location     = request.args.get("location", "")
    patient_name = request.args.get("patient_name", "")
    patient_age  = request.args.get("patient_age", "")
    doctor_name  = request.args.get("doctor_name", session.get("doctor_name", "Doctor"))

    params = (f"?confidence={confidence}&location={location}"
              f"&patient_name={patient_name}&patient_age={patient_age}"
              f"&doctor_name={doctor_name}")

    if "Glioma" in tumor_type:
        return redirect(f"/report_glioma{params}")
    elif "Meningioma" in tumor_type:
        return redirect(f"/report_meningioma{params}")
    elif "Pituitary" in tumor_type:
        return redirect(f"/report_pituitary{params}")
    else:
        return redirect(f"/report_notumor{params}")

@app.route("/report_glioma")
def report_glioma():
    if "doctor_id" not in session:
        return redirect(url_for("doctor_login_page"))
    return render_template("report_glioma.html")

@app.route("/report_meningioma")
def report_meningioma():
    if "doctor_id" not in session:
        return redirect(url_for("doctor_login_page"))
    return render_template("report_meningioma.html")

@app.route("/report_pituitary")
def report_pituitary():
    if "doctor_id" not in session:
        return redirect(url_for("doctor_login_page"))
    return render_template("report_pituitary.html")

@app.route("/report_notumor")
def report_notumor():
    if "doctor_id" not in session:
        return redirect(url_for("doctor_login_page"))
    return render_template("report_notumor.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("doctor_login_page"))

if __name__ == "__main__":
    app.run(debug=True)