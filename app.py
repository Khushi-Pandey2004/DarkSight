from flask import Flask, render_template, Response, jsonify
from picamera2 import Picamera2
import face_recognition
import cv2
import os
import time
import RPi.GPIO as GPIO

app = Flask(__name__)

# ---------------- BUZZER ----------------
BUZZER = 18

try:
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup(BUZZER, GPIO.OUT)
    buzzer = GPIO.PWM(BUZZER, 1000)
except:
    print("GPIO already in use or not available")
    buzzer = None

last_alert_time = 0

def buzz():
    global last_alert_time

    if buzzer is None:
        return

    now = time.time()

    if now - last_alert_time < 5:
        return

    last_alert_time = now

    for _ in range(2):
        buzzer.start(50)
        time.sleep(0.2)
        buzzer.stop()
        time.sleep(0.1)

# ---------------- LOAD FACES ----------------
known_encodings = []
known_names = []

faces_path = "faces"

if os.path.exists(faces_path):
    for file in os.listdir(faces_path):
        img_path = os.path.join(faces_path, file)

        try:
            img = face_recognition.load_image_file(img_path)
            enc = face_recognition.face_encodings(img)

            if enc:
                known_encodings.append(enc[0])
                known_names.append(os.path.splitext(file)[0])
        except:
            print("Skipping file:", file)

print("Loaded faces:", known_names)

# ---------------- CAMERA ----------------
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (640, 480)})
picam2.configure(config)
picam2.start()

# ---------------- GLOBAL FLAGS ----------------
process_frame = True

intruder_active = False
last_intruder_time = 0

# ---------------- STREAM ----------------
def generate_frames():
    global process_frame, intruder_active, last_intruder_time

    while True:
        frame = picam2.capture_array()

        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        if process_frame:
            face_locations = face_recognition.face_locations(rgb_small)
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)
        else:
            face_locations = []
            face_encodings = []

        process_frame = not process_frame

        for (top, right, bottom, left), encoding in zip(face_locations, face_encodings):

            matches = face_recognition.compare_faces(known_encodings, encoding)
            name = "Intruder"

            if True in matches:
                name = known_names[matches.index(True)]
            else:
                # 🚨 INTRUDER DETECTED
                intruder_active = True
                last_intruder_time = time.time()

                timestamp = time.strftime("%Y%m%d-%H%M%S")
                os.makedirs("captures", exist_ok=True)
                cv2.imwrite(f"captures/intruder_{timestamp}.jpg", frame)

                buzz()

            # scale back
            top *= 2
            right *= 2
            bottom *= 2
            left *= 2

            color = (0, 255, 0) if name != "Intruder" else (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame_bytes + b'\r\n')

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video")
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/status")
def status():
    global intruder_active, last_intruder_time

    # show popup for 5 seconds after detection
    if intruder_active and (time.time() - last_intruder_time < 5):
        return jsonify({"intruder": True})

    intruder_active = False
    return jsonify({"intruder": False})

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
