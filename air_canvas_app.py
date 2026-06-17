import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import easyocr
from googletrans import Translator
import pyttsx3
import os
import time

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

print("Loading OCR model... (this may take a moment)")
reader = easyocr.Reader(['en'])

translator = Translator()

tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 150)
tts_engine.setProperty('volume', 0.9)

colors = {
    'blue': (255, 0, 0),
    'green': (0, 255, 0),
    'red': (0, 0, 255),
    'yellow': (0, 255, 255),
    'white': (255, 255, 255)
}

color_names = ['blue', 'green', 'red', 'yellow', 'white']

languages = {
    'Hindi': 'hi',
    'Spanish': 'es',
    'French': 'fr',
    'German': 'de',
    'Japanese': 'ja'
}


class Button:
    def __init__(self, x, y, w, h, text, color=(100, 100, 100), text_color=(255, 255, 255)):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.text = text
        self.color = color
        self.text_color = text_color
        self.hover_color = (150, 150, 150)
        self.is_hovered = False
        self.enabled = True
    
    def draw(self, frame):
        if not self.enabled:
            color = (70, 70, 70)
        else:
            color = self.hover_color if self.is_hovered else self.color
        
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.w, self.y + self.h), color, -1)
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.w, self.y + self.h), (255, 255, 255), 2)
        
        text_size = cv2.getTextSize(self.text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        text_x = self.x + (self.w - text_size[0]) // 2
        text_y = self.y + (self.h + text_size[1]) // 2
        
        cv2.putText(frame, self.text, (text_x, text_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.text_color, 2)
    
    def is_clicked(self, x, y):
        if not self.enabled:
            return False
        return self.x <= x <= self.x + self.w and self.y <= y <= self.y + self.h
    
    def update_hover(self, x, y):
        if self.enabled:
            self.is_hovered = self.is_clicked(x, y)


class GestureDetector:
    
    def __init__(self):
        self.tip_ids = [4, 8, 12, 16, 20]
        self.pip_ids = [3, 6, 10, 14, 18]
    
    def count_fingers(self, hand_landmarks, handedness):
        fingers = []
        
        if handedness == "Right":
            if hand_landmarks.landmark[self.tip_ids[0]].x < hand_landmarks.landmark[self.pip_ids[0]].x:
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            if hand_landmarks.landmark[self.tip_ids[0]].x > hand_landmarks.landmark[self.pip_ids[0]].x:
                fingers.append(1)
            else:
                fingers.append(0)
        
        for i in range(1, 5):
            if hand_landmarks.landmark[self.tip_ids[i]].y < hand_landmarks.landmark[self.pip_ids[i]].y:
                fingers.append(1)
            else:
                fingers.append(0)
        
        return sum(fingers)
    
    def detect_gesture(self, hand_landmarks, handedness):
        finger_count = self.count_fingers(hand_landmarks, handedness)
        
        fingers = []
        
        if handedness == "Right":
            fingers.append(1 if hand_landmarks.landmark[self.tip_ids[0]].x < hand_landmarks.landmark[self.pip_ids[0]].x else 0)
        else:
            fingers.append(1 if hand_landmarks.landmark[self.tip_ids[0]].x > hand_landmarks.landmark[self.pip_ids[0]].x else 0)
        
        for i in range(1, 5):
            fingers.append(1 if hand_landmarks.landmark[self.tip_ids[i]].y < hand_landmarks.landmark[self.pip_ids[i]].y else 0)
        
        if finger_count == 1 and fingers[1] == 1:
            return "INDEX", finger_count
        elif finger_count == 0:
            return "FIST", finger_count
        elif finger_count == 5:
            return "FIVE", finger_count
        elif finger_count == 2 and fingers[1] == 1 and fingers[2] == 1:
            return "TWO", finger_count
        elif finger_count >= 4:
            return "PALM", finger_count
        else:
            return "UNKNOWN", finger_count


class AirCanvasOCR:
    def __init__(self, frame_width, frame_height):
        self.drawing = False
        self.points = []
        self.recognized_text = ""
        self.translated_text = ""
        self.current_color_idx = 0
        self.current_color = colors[color_names[self.current_color_idx]]
        self.save_counter = 0
        self.show_lang_menu = False
        self.selected_language = "Hindi"
        
        button_y = frame_height - 60
        button_width = 120
        button_height = 45
        
        self.buttons = {
            'translate': Button(frame_width - 260, button_y, button_width, button_height, 
                              'Translate', (0, 100, 200)),
            'speak': Button(frame_width - 130, button_y, button_width, button_height, 
                          'Speak', (0, 150, 0))
        }
        
        lang_button_y = frame_height - 200
        lang_button_width = 100
        lang_button_height = 35
        lang_spacing = 110
        
        self.lang_buttons = {}
        for i, (lang_name, lang_code) in enumerate(languages.items()):
            self.lang_buttons[lang_name] = Button(
                frame_width - 560 + i * lang_spacing, lang_button_y, 
                lang_button_width, lang_button_height,
                lang_name, (50, 50, 150), (255, 255, 255)
            )
    
    def recognize_text_from_canvas(self, canvas):
        cv2.imwrite('temp_canvas.png', canvas)
        result = reader.readtext('temp_canvas.png', detail=0)
        if os.path.exists('temp_canvas.png'):
            os.remove('temp_canvas.png')
        return ' '.join(result) if result else "No text detected"
    
    def translate_text(self, text, target_lang='hi'):
        try:
            translation = translator.translate(text, dest=target_lang)
            return translation.text
        except Exception as e:
            return f"Translation error: {str(e)}"
    
    def speak_text(self, text):
        try:
            tts_engine.say(text)
            tts_engine.runAndWait()
        except Exception as e:
            print(f"TTS Error: {e}")
    
    def change_color(self):
        self.current_color_idx = (self.current_color_idx + 1) % len(color_names)
        self.current_color = colors[color_names[self.current_color_idx]]
    
    def save_canvas(self, canvas):
        self.save_counter += 1
        filename = f"canvas_drawing_{self.save_counter}.png"
        cv2.imwrite(filename, canvas)


def mouse_callback(event, x, y, flags, param):
    app = param['app']
    
    for button in app.buttons.values():
        button.update_hover(x, y)
    
    if app.show_lang_menu:
        for button in app.lang_buttons.values():
            button.update_hover(x, y)
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if app.buttons['translate'].is_clicked(x, y):
            if app.recognized_text and app.recognized_text != "No text detected":
                app.show_lang_menu = not app.show_lang_menu
        
        elif app.buttons['speak'].is_clicked(x, y):
            text_to_speak = app.translated_text if app.translated_text else app.recognized_text
            if text_to_speak and text_to_speak != "No text detected":
                app.speak_text(text_to_speak)
        
        if app.show_lang_menu:
            for lang_name, button in app.lang_buttons.items():
                if button.is_clicked(x, y):
                    app.selected_language = lang_name
                    app.show_lang_menu = False
                    lang_code = languages[lang_name]
                    app.translated_text = app.translate_text(app.recognized_text, lang_code)
                    break


def draw_ui(frame, app, current_gesture, gesture_progress):
    h, w, _ = frame.shape
    
    cv2.rectangle(frame, (0, 0), (w, 140), (50, 50, 50), -1)
    
    cv2.putText(frame, 'AIR CANVAS - GESTURE CONTROL', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    
    if app.drawing:
        cv2.putText(frame, f'Drawing - Color: {color_names[app.current_color_idx].upper()}', 
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, app.current_color, 2)
    else:
        cv2.putText(frame, 'Ready to Draw', (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    if current_gesture:
        cv2.putText(frame, f'Gesture: {current_gesture}', (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if gesture_progress > 0:
            bar_width = int(300 * gesture_progress)
            cv2.rectangle(frame, (10, 110), (310, 130), (100, 100, 100), 2)
            cv2.rectangle(frame, (10, 110), (10 + bar_width, 130), (0, 255, 0), -1)
    
    cv2.rectangle(frame, (0, 160), (280, h-120), (50, 50, 50), -1)
    cv2.rectangle(frame, (0, 160), (280, h-120), (255, 255, 255), 2)
    
    cv2.putText(frame, 'GESTURE CONTROLS:', (10, 185),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    gestures_info = [
        ('INDEX (1)', 'Start Drawing'),
        ('TWO (2)', 'Change Color'),
        ('PALM (4+)', 'Clear Canvas'),
        ('FIVE (5)', 'Stop & Recognize'),
        ('FIST (0)', 'Save Drawing')
    ]
    
    y_offset = 220
    for gesture, action in gestures_info:
        cv2.putText(frame, gesture, (15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv2.putText(frame, action, (15, y_offset + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        y_offset += 55
    
    if app.recognized_text:
        cv2.rectangle(frame, (w-400, 160), (w-10, h-120), (40, 40, 40), -1)
        cv2.rectangle(frame, (w-400, 160), (w-10, h-120), (255, 255, 255), 2)
        
        cv2.putText(frame, 'RECOGNIZED TEXT:', (w-390, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        words = app.recognized_text.split()
        line = ""
        y_pos = 220
        for word in words:
            if len(line + word) < 30:
                line += word + " "
            else:
                cv2.putText(frame, line, (w-390, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                line = word + " "
                y_pos += 25
        if line:
            cv2.putText(frame, line, (w-390, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        if app.translated_text:
            y_pos += 40
            cv2.putText(frame, f'{app.selected_language.upper()}:', (w-390, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            words = app.translated_text.split()
            line = ""
            y_pos += 25
            for word in words:
                if len(line + word) < 30:
                    line += word + " "
                else:
                    cv2.putText(frame, line, (w-390, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    line = word + " "
                    y_pos += 25
            if line:
                cv2.putText(frame, line, (w-390, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    app.buttons['translate'].enabled = bool(app.recognized_text and app.recognized_text != "No text detected")
    app.buttons['speak'].enabled = bool(app.recognized_text and app.recognized_text != "No text detected")
    
    for button in app.buttons.values():
        button.draw(frame)
    
    if app.show_lang_menu:
        cv2.rectangle(frame, (w-570, h-215), (w-10, h-155), (30, 30, 30), -1)
        cv2.rectangle(frame, (w-570, h-215), (w-10, h-155), (255, 255, 255), 2)
        cv2.putText(frame, 'SELECT LANGUAGE:', (w-560, h-190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        for button in app.lang_buttons.values():
            button.draw(frame)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    ret, frame = cap.read()
    if not ret:
        print("Error: Cannot access webcam")
        return
    
    h, w, _ = frame.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    
    app = AirCanvasOCR(w, h)
    gesture_detector = GestureDetector()
    
    callback_params = {'app': app}
    window_name = 'GestureFlow - Air Canvas'
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback, callback_params)
    
    current_gesture = None
    gesture_start_time = None
    gesture_hold_time = 1.5
    
    with mp_hands.Hands(
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
        max_num_hands=1
    ) as hands:
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            
            detected_gesture = None
            gesture_progress = 0
            
            if result.multi_hand_landmarks and result.multi_handedness:
                for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    hand_label = handedness.classification[0].label
                    gesture_type, finger_count = gesture_detector.detect_gesture(hand_landmarks, hand_label)
                    detected_gesture = f"{gesture_type} ({finger_count})"
                    
                    index_tip = hand_landmarks.landmark[8]
                    x = int(index_tip.x * w)
                    y = int(index_tip.y * h)
                    
                    if gesture_type != "UNKNOWN":
                        if current_gesture == gesture_type:
                            elapsed = time.time() - gesture_start_time
                            gesture_progress = min(elapsed / gesture_hold_time, 1.0)
                            
                            if elapsed >= gesture_hold_time:
                                if gesture_type == "INDEX":
                                    app.drawing = True
                                elif gesture_type == "TWO":
                                    app.change_color()
                                    gesture_start_time = time.time()
                                elif gesture_type == "PALM":
                                    canvas[:] = 0
                                    app.points = []
                                    app.recognized_text = ""
                                    app.translated_text = ""
                                    app.show_lang_menu = False
                                    gesture_start_time = time.time()
                                elif gesture_type == "FIVE":
                                    app.drawing = False
                                    app.recognized_text = app.recognize_text_from_canvas(canvas)
                                    gesture_start_time = time.time()
                                elif gesture_type == "FIST":
                                    app.save_canvas(canvas)
                                    gesture_start_time = time.time()
                        else:
                            current_gesture = gesture_type
                            gesture_start_time = time.time()
                    
                    if app.drawing and gesture_type == "INDEX":
                        cv2.circle(frame, (x, y), 10, app.current_color, -1)
                        app.points.append((x, y))
                        
                        if len(app.points) > 1:
                            for i in range(1, len(app.points)):
                                cv2.line(canvas, app.points[i-1], app.points[i], 
                                       app.current_color, 5)
                    else:
                        if len(app.points) > 0:
                            app.points = []
            
            gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray_canvas, 1, 255, cv2.THRESH_BINARY)
            mask_inv = cv2.bitwise_not(mask)
            
            frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
            canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)
            combined = cv2.add(frame_bg, canvas_fg)
            
            draw_ui(combined, app, detected_gesture, gesture_progress)
            
            cv2.imshow(window_name, combined)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cap.release()
    cv2.destroyAllWindows()
    tts_engine.stop()


if __name__ == "__main__":
    main()
