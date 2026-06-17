import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import joblib
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

alphabet_model = tf.keras.models.load_model("alphabet_model.keras")
alphabet_classes = np.load("alphabet_classes.npy", allow_pickle=True)
alphabet_scaler = joblib.load("alphabet_scaler.pkl")

digits_model = tf.keras.models.load_model("digits_model.keras")
digits_classes = np.load("digits_classes.npy", allow_pickle=True)
digits_scaler = joblib.load("digits_scaler.pkl")

mode = "alphabet"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    exit()

prediction_buffer = []
BUFFER_SIZE = 5

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    predicted = "?"
    confidence = 0

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            input_data = np.array(landmarks).reshape(1, -1)

            try:
                if mode == "alphabet":
                    input_data = alphabet_scaler.transform(input_data)
                    pred = alphabet_model.predict(input_data, verbose=0)
                    classes = alphabet_classes

                else:
                    input_data = digits_scaler.transform(input_data)
                    pred = digits_model.predict(input_data, verbose=0)
                    classes = digits_classes

                idx = np.argmax(pred)
                conf = np.max(pred)

                prediction_buffer.append(idx)

                if len(prediction_buffer) > BUFFER_SIZE:
                    prediction_buffer.pop(0)

                final_idx = max(set(prediction_buffer),
                                key=prediction_buffer.count)

                if conf > 0.7:
                    predicted = classes[final_idx]
                    confidence = conf

            except Exception as e:
                print("Prediction error:", e)

    else:
        prediction_buffer.clear()

    cv2.rectangle(frame, (0,0), (600,100), (0,0,0), -1)

    cv2.putText(
        frame,
        f"Mode: {mode.upper()}",
        (10,30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"{predicted} ({int(confidence*100)}%)",
        (10,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (255,255,255),
        2
    )

    cv2.putText(
        frame,
        "L: Letters | D: Digits | Q: Quit",
        (10, frame.shape[0]-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0,255,0),
        1
    )

    cv2.imshow("ASL Recognition", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('l'):
        mode = "alphabet"
        prediction_buffer.clear()
    elif key == ord('d'):
        mode = "digits"
        prediction_buffer.clear()

cap.release()
cv2.destroyAllWindows()
hands.close()
