# GestureFlow: Real-Time Hand Gesture Analysis & Air Canvas

## 🚀 Project Overview
**GestureFlow** is an advanced computer vision project that leverages deep learning and real-time hand tracking to create an interactive "Air Canvas." Users can draw in the air using hand gestures, recognize handwritten text via OCR, translate it into multiple languages, and convert it to speech.

---

## 🛠️ Key Achievements
- **High Accuracy Model**: Trained a TensorFlow deep learning model on custom hand landmark datasets, achieving **90%+ accuracy**.
- **Real-Time Inference**: Built a highly optimized OpenCV pipeline for seamless interaction with minimal latency.
- **Modular OOP Architecture**: Designed using Object-Oriented Programming principles, separating hand detection, application logic, and UI components.
- **Full-Stack Gesture Logic**: Integrated **MediaPipe** for tracking, **EasyOCR** for text recognition, **GoogleTrans** for translation, and **Pyttsx3** for Text-to-Speech (TTS).

---

## 📁 Project Structure & Modular Design
The project is built with a clear separation of concerns:

1.  **Data Layer**: `preprocess_digits.py`, `preprocess_alphabet.py` - Responsible for data ingestion and landmark extraction.
2.  **Inference Layer**: `GestureDetector` class in `air_canvas_app.py` - Handles real-time hand tracking and gesture classification.
3.  **Logic/Output Layer**: `AirCanvasOCR` class - Manages the drawing state, OCR processing, translation, and speech output.
4.  **UI Layer**: `Button` class - Custom UI components rendered using OpenCV.

---

## 🧠 Deep Learning Pipeline: Every Detail

### 1. Data Collection & Preprocessing
Instead of training on raw images (which is computationally expensive), GestureFlow trains on **3D Hand Landmarks**. 

**How the dataset is obtained:**
In `preprocess_digits.py`, we use MediaPipe to extract 21 landmarks per hand. Each landmark has `x`, `y`, and `z` coordinates, resulting in **63 features** per frame.

```python
# Lines 53-63 in preprocess_digits.py
results = hands.process(img_rgb)
if results.multi_hand_landmarks:
    hand_landmarks = results.multi_hand_landmarks[0]
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x, lm.y, lm.z]) # Extracting 63 features
    data.append(landmarks)
    labels.append(str(class_name))
```

### 2. Model Architecture
The model is a Deep Neural Network (DNN) built with **TensorFlow/Keras**. It uses:
- **Dense Layers**: For feature extraction.
- **BatchNormalization**: To speed up training and stabilize the learning process.
- **Dropout**: To prevent overfitting.

### 3. Training the Model
The core training logic resides in `train_model.py`.

**The exact line of code that trains the dataset:**
```python
# Line 79 in train_model.py
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)
```

**Training Optimization:**
- **`ReduceLROnPlateau`**: Dynamically lowers the learning rate when the model stops improving.
- **`EarlyStopping`**: Stops training if the validation loss doesn't improve for 5 consecutive epochs, restoring the best weights.

---

## 🖐️ Real-Time Gesture Logic
The application uses a state machine to interpret gestures:

| Gesture | Finger Count | Action |
| :--- | :--- | :--- |
| **INDEX** | 1 | Start Drawing |
| **TWO** | 2 | Change Color |
| **PALM** | 4+ | Clear Canvas |
| **FIVE** | 5 | Stop Drawing & Run OCR |
| **FIST** | 0 | Save Drawing as Image |

---

## ⚡ Performance Optimizations
1.  **Webcam Inversion**: `cv2.flip(frame, 1)` is used to ensure the camera acts like a mirror, making drawing intuitive.
2.  **Bitwise Masking**: Instead of redrawing the entire canvas every frame, we use OpenCV bitwise operations (`cv2.bitwise_and`, `cv2.add`) to overlay the drawing canvas onto the live feed efficiently.
3.  **Frame Rate Management**: Landmark detection is restricted to one hand at a time to maintain high FPS.

---

## 🛠️ How to Run
1.  **Preprocess**: Run `python preprocess_digits.py` to generate the CSV.
2.  **Train**: Run `python train_model.py` to train the `.keras` model.
3.  **Launch**: Run `python air_canvas_app.py` to start the interactive Air Canvas.

---

## 🔄 SDLC & Version Control
The project was managed using a **Git Flow** strategy:
- `main`: Production-ready code.
- `feature/hand-tracking`: Initial MediaPipe integration.
- `feature/ocr-integration`: Adding EasyOCR and Translation.
- `feature/modular-refactor`: Converting scripts to OOP-based architecture.
