
import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

FINGERTIPS = [8, 12, 16, 20]


def normalize_landmarks(hand):

    points = np.array([
        [lm.x, lm.y, lm.z]
        for lm in hand.landmark
    ])

    points = points - points[0]

    scale = np.linalg.norm(points[9])

    if scale > 0:
        points = points / scale

    return points


def calculate_openness(points):

    distances = []

    for tip in FINGERTIPS:

        distance = np.linalg.norm(
            points[tip] - points[0]
        )

        distances.append(distance)

    return np.mean(distances)


while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        points = normalize_landmarks(hand)

        openness = calculate_openness(points)

        cv2.putText(
            frame,
            f"Openness: {openness:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        h, w = frame.shape[:2]

        wrist = hand.landmark[0]

        x1 = int(wrist.x * w)
        y1 = int(wrist.y * h)

        for tip in FINGERTIPS:

            landmark = hand.landmark[tip]

            x2 = int(landmark.x * w)
            y2 = int(landmark.y * h)

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 255),
                2
            )

    cv2.imshow("Goodbye Movement Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
