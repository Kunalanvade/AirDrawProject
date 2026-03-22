import cv2
import mediapipe as mp
import numpy as np
import math
import random

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

prev_x, prev_y = 0, 0
smooth_x, smooth_y = 0, 0
alpha = 0.5

strokes = []
current_stroke = []

mode = "DRAW"

dragging = False
selected_stroke = None
anchor_index = 0

def draw_glow_line(img, pt1, pt2, color):
    cv2.line(img, pt1, pt2, color, 12)
    cv2.line(img, pt1, pt2, color, 8)
    cv2.line(img, pt1, pt2, color, 3)

def draw_sparks(img, x, y):
    for _ in range(5):
        dx = random.randint(-10, 10)
        dy = random.randint(-10, 10)
        cv2.circle(img, (x+dx, y+dy), 2, (0, 255, 255), -1)

def fingers_up(handLms):
    fingers = []
    fingers.append(1 if handLms.landmark[4].x < handLms.landmark[3].x else 0)

    tips = [8, 12, 16, 20]
    for tip in tips:
        fingers.append(1 if handLms.landmark[tip].y < handLms.landmark[tip - 2].y else 0)

    return fingers

def find_nearest_stroke_and_index(x, y):
    for stroke in strokes:
        for i, (px, py) in enumerate(stroke):
            if abs(px - x) < 40 and abs(py - y) < 40:
                return stroke, i
    return None, None

def erase_strokes(x, y):
    global strokes
    new_strokes = []
    for stroke in strokes:
        keep = True
        for px, py in stroke:
            if abs(px - x) < 40 and abs(py - y) < 40:
                keep = False
                break
        if keep:
            new_strokes.append(stroke)
    strokes = new_strokes

cv2.namedWindow("Neon Air Draw", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Neon Air Draw", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    if not success:
        break

    h, w, _ = frame.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # 👉 UI BAR
    cv2.rectangle(img, (0, 0), (w, 80), (30, 30, 30), -1)

    cv2.putText(img, "DRAW", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0) if mode=="DRAW" else (255,255,255), 2)

    cv2.putText(img, "ERASE", (200, 50), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0) if mode=="ERASE" else (255,255,255), 2)

    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.multi_hand_landmarks:
        handLms = results.multi_hand_landmarks[0]

        x = int(handLms.landmark[8].x * w)
        y = int(handLms.landmark[8].y * h)

        x2 = int(handLms.landmark[4].x * w)
        y2 = int(handLms.landmark[4].y * h)

        smooth_x = int(alpha * x + (1 - alpha) * smooth_x)
        smooth_y = int(alpha * y + (1 - alpha) * smooth_y)

        distance = math.hypot(x2 - x, y2 - y)
        fingers = fingers_up(handLms)

        # 👉 MODE SELECT
        if smooth_y < 80:
            prev_x, prev_y = 0, 0

            if 0 < smooth_x < 150:
                mode = "DRAW"
            elif 150 < smooth_x < 300:
                mode = "ERASE"

        else:

            # 🤏 PINCH = MOVE
            if distance < 40:
                prev_x, prev_y = 0, 0

                if not dragging:
                    selected_stroke, anchor_index = find_nearest_stroke_and_index(smooth_x, smooth_y)
                    dragging = True if selected_stroke else False

                if dragging and selected_stroke:
                    anchor_x, anchor_y = selected_stroke[anchor_index]

                    dx = smooth_x - anchor_x
                    dy = smooth_y - anchor_y

                    for i in range(len(selected_stroke)):
                        px, py = selected_stroke[i]
                        selected_stroke[i] = (px + dx, py + dy)

            else:
                dragging = False
                selected_stroke = None

                # ✍️ DRAW (strict)
                if mode == "DRAW":
                    if fingers == [0,1,0,0,0]:
                        if prev_x == 0:
                            prev_x, prev_y = smooth_x, smooth_y

                        current_stroke.append((smooth_x, smooth_y))
                        draw_sparks(img, smooth_x, smooth_y)

                        prev_x, prev_y = smooth_x, smooth_y
                    else:
                        prev_x, prev_y = 0, 0

                # 🧽 ERASE
                elif mode == "ERASE":
                    erase_strokes(smooth_x, smooth_y)
                    prev_x, prev_y = 0, 0
                    cv2.circle(img, (smooth_x, smooth_y), 20, (255,255,255), 2)

        # 🔵 BLUE HAND (fixed)
        mp_draw.draw_landmarks(
            img,
            handLms,
            mp_hands.HAND_CONNECTIONS,
            mp_draw.DrawingSpec(color=(255, 255, 0), thickness=2),
            mp_draw.DrawingSpec(color=(255, 255, 0), thickness=2)
        )

    # SAVE stroke
    if prev_x == 0 and current_stroke:
        strokes.append(current_stroke)
        current_stroke = []

    # DRAW ALL
    for stroke in strokes:
        color = (0,255,255) if stroke == selected_stroke else (0,0,255)  # 🟡 selected
        for i in range(1, len(stroke)):
            draw_glow_line(img, stroke[i-1], stroke[i], color)

    for i in range(1, len(current_stroke)):
        draw_glow_line(img, current_stroke[i-1], current_stroke[i], (0,0,255))

    cv2.imshow("Neon Air Draw", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()