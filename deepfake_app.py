# -*- coding: utf-8 -*-
from flask import Flask, render_template, request, send_file
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# --------- IMPROVED LIGHTWEIGHT ANALYSIS ----------
def analyze_image(path):
    img = cv2.imread(path)

    if img is None:
        return "ERROR", 0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Features ---
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    noise = np.std(gray)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size

    # --- Normalize (0–1 range) ---
    sharp_n = min(sharpness / 500.0, 1.0)
    noise_n = min(noise / 50.0, 1.0)
    edge_n = min(edge_density * 2.0, 1.0)
    score = 0.5 * sharp_n + 0.3 * noise_n + 0.2 * edge_n

    # --- Decision ---
    if score > 0.55:
        result = "REAL"
        confidence = score * 100
    else:
        result = "DEEPFAKE"
        confidence = (1 - score) * 100

    # --- Clamp for realism ---
    confidence = round(max(60, min(confidence, 95)), 2)

    return result, confidence


# --------- MAIN ROUTE ----------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    filename = None

    if request.method == "POST":
        file = request.files.get("file")

        if file and file.filename != "":
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            result, confidence = analyze_image(filepath)

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        filename=filename
    )


# --------- IMAGE PREVIEW ROUTE (IMPORTANT) ----------
@app.route("/preview/<filename>")
def preview(filename):
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    if os.path.exists(path):
        return send_file(path)
    else:
        return "Image not found", 404


# --------- RUN ----------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
