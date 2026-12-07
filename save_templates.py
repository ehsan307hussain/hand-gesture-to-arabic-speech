import cv2
import mediapipe as mp
import numpy as np
import json
import os

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

templates = {}

if os.path.exists("templates.json"):
    with open("templates.json", "r") as file:
        templates = json.load(file)


def normalize_landmarks(hand):

    points = np.array([
        [lm.x, lm.y, lm.z]
        for lm in hand.landmark
    ])

    # Make the wrist the origin
    points = points - points[0]

    # Calculate reference hand size
    scale = np.linalg.norm(points[9])

    if scale > 0:
        points = points / scale

    return points.flatten().tolist()


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    features = None

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        features = normalize_landmarks(hand)

    cv2.putText(
        frame,
        "1: WATER  2: HELP  3: STOP, 4: GOODBYE",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("Save Hand Templates", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    signs = {
        ord("1"): "WATER",
        ord("2"): "HELP",
        ord("3"): "STOP",
        ord("4"): "GOODBYE"
    }

    if key in signs and features is not None:

        label = signs[key]

        templates[label] = features

        with open("templates.json", "w") as file:
            json.dump(templates, file, indent=4)

        print(f"{label} template saved!")


cap.release()
hands.close()
cv2.destroyAllWindows()
