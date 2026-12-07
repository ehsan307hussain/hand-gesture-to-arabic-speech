
import cv2
import mediapipe as mp
import numpy as np
import json

THRESHOLD = 1.0

# Load saved templates
with open("templates.json", "r") as file:
    templates = json.load(file)

messages = {
    "WATER": "I need water",
    "HELP": "I need help",
    "STOP": "Stop"
}

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)


def normalize_landmarks(hand):

    points = np.array([
        [lm.x, lm.y, lm.z]
        for lm in hand.landmark
    ])

    # Make the wrist the origin
    points = points - points[0]

    # Normalize hand size
    scale = np.linalg.norm(points[9])

    if scale > 0:
        points = points / scale

    return points.flatten()


def recognize_sign(features):

    distances = {}

    # Compare with each saved template
    for label, template in templates.items():

        template = np.array(template)

        distance = np.linalg.norm(
            features - template
        )

        distances[label] = distance

    # Find the closest template
    best_match = min(distances, key=distances.get)

    best_distance = distances[best_match]

    # Reject unrelated gestures
    if best_distance > THRESHOLD:
        best_match = "UNKNOWN"

    return best_match, distances


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    message = "No hand detected"
    color = (0, 0, 255)

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        features = normalize_landmarks(hand)

        label, distances = recognize_sign(features)

        message = messages.get(label, "Unknown gesture")

        if label != "UNKNOWN":
            color = (0, 255, 0)

        # Display all matching distances
        y = 70

        for name, distance in distances.items():

            cv2.putText(
                frame,
                f"{name}: {distance:.2f}",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            y += 35

    # Display recognized message
    cv2.putText(
        frame,
        message,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2
    )

    cv2.imshow("Hand Sign Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
hands.close()
cv2.destroyAllWindows()
