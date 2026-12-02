"""
Task 2: Emotion-aware Cognitive Assistant using Facial Expression Detection.
Perceive (webcam) -> detect face (Haar cascade) -> classify emotion (CNN)
-> smooth over time -> reason (rule-based) -> respond (text / speech).

Run from the same folder:
    python lab11_emotion_assistant.py                # live webcam, q to quit
    python lab11_emotion_assistant.py --image a.jpg  # single image
"""
import argparse
import json
import time
from collections import Counter, deque

import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "emotion_model.keras"
CLASSES_PATH = "class_names.json"

# Cognitive layer: recognised emotion -> supportive response / suggested action
RESPONSES = {
    "happy":    "You look happy! Great energy - a good time to tackle something creative.",
    "sad":      "You seem a bit down. Would you like a short break, or some calming music?",
    "angry":    "You look frustrated. Try a slow breath: in for 4 seconds, out for 6.",
    "fear":     "You seem anxious. You're safe - let's take things one small step at a time.",
    "surprise": "Something unexpected? Take a moment to process it. I'm here if you need help.",
    "disgust":  "That doesn't look pleasant. Want me to change the task or the content?",
    "neutral":  "You seem calm and focused. I'll stay quiet unless you need me.",
}
COLORS = {"happy": (0, 200, 0), "sad": (200, 100, 0), "angry": (0, 0, 220), "fear": (150, 0, 150),
          "surprise": (0, 200, 220), "disgust": (0, 120, 80), "neutral": (180, 180, 180)}


def load():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH) as f:
        classes = json.load(f)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return model, classes, cascade


def predict_faces(frame, model, classes, cascade):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.3, 5, minSize=(60, 60))
    results = []
    for (x, y, w, h) in faces:
        roi = cv2.resize(gray[y:y + h, x:x + w], (48, 48)).astype("float32") / 255.0
        probs = model.predict(roi[None, :, :, None], verbose=0)[0]
        results.append(((x, y, w, h), classes[int(np.argmax(probs))], float(np.max(probs))))
    return results


def speak(text):
    try:
        import pyttsx3
        e = pyttsx3.init(); e.say(text); e.runAndWait()
    except Exception:
        pass


def run_image(path):
    model, classes, cascade = load()
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Cannot read image: {path}")
    for (x, y, w, h), emo, conf in predict_faces(frame, model, classes, cascade):
        print(f"Detected: {emo} ({conf:.0%})\nAssistant: {RESPONSES[emo]}")
        cv2.rectangle(frame, (x, y), (x + w, y + h), COLORS[emo], 2)
        cv2.putText(frame, f"{emo} {conf:.0%}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[emo], 2)
    cv2.imwrite("result.jpg", frame)
    print("Annotated image saved to result.jpg")


def run_webcam(use_speech):
    model, classes, cascade = load()
    cap = cv2.VideoCapture(0)
    history = deque(maxlen=15)          # temporal smoothing against flicker
    last_msg, last_time, COOLDOWN = None, 0, 10
    message = ""
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        for (x, y, w, h), emo, conf in predict_faces(frame, model, classes, cascade):
            history.append(emo)
            stable = Counter(history).most_common(1)[0][0]
            cv2.rectangle(frame, (x, y), (x + w, y + h), COLORS[stable], 2)
            cv2.putText(frame, f"{stable} ({conf:.0%})", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[stable], 2)
            # Respond only when the emotion is stable, and not too often
            if (len(history) == history.maxlen and history.count(stable) > 10
                    and stable != last_msg and time.time() - last_time > COOLDOWN):
                message, last_msg, last_time = RESPONSES[stable], stable, time.time()
                print("Assistant:", message)
                if use_speech:
                    speak(message)
        cv2.putText(frame, message[:70], (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("Emotion-aware Cognitive Assistant (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--speak", action="store_true")
    a = ap.parse_args()
    run_image(a.image) if a.image else run_webcam(a.speak)
