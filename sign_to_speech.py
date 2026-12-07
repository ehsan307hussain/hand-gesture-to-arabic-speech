import cv2
import mediapipe as mp
import numpy as np
import json
import pygame
import time
from pathlib import Path

THRESHOLD = 1.0
HOLD_TIME = 0.5
RESET_TIME = 0.5
OPEN_THRESHOLD = 1.45
BENT_THRESHOLD = 0.95
WAVE_TIME = 1.2
STATIC_DELAY = 0.4
BASE_DIR = Path(__file__).resolve().parent
messages = {'WATER':'I need water', 'HELP':'I need help', 'STOP':'Stop', 'GOODBYE':'Goodbye'}
with open(BASE_DIR / 'templates.json') as f:
    templates = {k: np.array(v) for k,v in json.load(f).items() if k in ('WATER','HELP','STOP')}
audio_files = {k: BASE_DIR / 'audio' / f'{k}.mp3' for k in messages}
for path in audio_files.values():
    if not path.is_file():
        raise FileNotFoundError(path)
pygame.mixer.init()
pygame.mixer.music.set_volume(1.0)
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
cap = cv2.VideoCapture(0)
current_sign = None
sign_start_time = time.monotonic()
last_spoken = None
wave_state = 0
wave_start = 0.0
wave_latched = False


def normalize_landmarks(hand):
    points = np.array([[lm.x,lm.y,lm.z] for lm in hand.landmark])
    points -= points[0].copy()
    scale = np.linalg.norm(points[9])
    return (points / scale if scale > 0 else points).flatten()


def recognize_sign(features):
    distances = {k: np.linalg.norm(features-v) for k,v in templates.items()}
    best = min(distances, key=distances.get)
    return (best if distances[best] <= THRESHOLD else 'UNKNOWN'), distances


def detect_goodbye(features, now):
    global wave_state, wave_start, wave_latched
    if features is None:
        wave_state = 0
        wave_latched = False
        return False, False, None
    points = features.reshape(21,3)
    openness = float(np.mean(np.linalg.norm(points[[8,12,16,20]], axis=1)))
    opened = openness >= OPEN_THRESHOLD
    bent = openness <= BENT_THRESHOLD
    if wave_latched:
        return True, True, openness
    if wave_state and now-wave_start > WAVE_TIME:
        wave_state = 0
    if wave_state == 0 and opened:
        wave_state = 1
        wave_start = now
    elif wave_state == 1:
        if bent:
            wave_state = 2
            wave_start = now
        elif opened:
            # Keep the open starting pose armed; static speech has its own delay.
            wave_start = now
    elif wave_state == 2 and opened:
        wave_state = 3
    elif wave_state == 3 and bent:
        wave_state = 4
    elif wave_state == 4 and opened:
        wave_latched = True
        wave_state = 0
        return True, True, openness
    return False, wave_state >= 2, openness


def speak_sign(label, now):
    global current_sign, sign_start_time, last_spoken
    if label != current_sign:
        current_sign = label
        sign_start_time = now
    duration = now-sign_start_time
    if label == 'WAIT':
        return
    if label not in audio_files:
        if duration >= RESET_TIME:
            last_spoken = None
        return
    delay = 0 if label == 'GOODBYE' else STATIC_DELAY if label in ('STOP','HELP') else HOLD_TIME
    if duration >= delay and label != last_spoken and not pygame.mixer.music.get_busy():
        pygame.mixer.music.load(str(audio_files[label]))
        pygame.mixer.music.play()
        last_spoken = label
        print(f'Speaking: {label}', flush=True)


try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame,1)
        results = hands.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        now = time.monotonic()
        features = None
        label = 'UNKNOWN'
        message = 'No hand detected'
        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame,hand,mp_hands.HAND_CONNECTIONS)
            features = normalize_landmarks(hand)
            label, distances = recognize_sign(features)
            message = messages.get(label,'Unknown gesture')
            for i,(name,distance) in enumerate(distances.items()):
                cv2.putText(frame,f'{name}: {distance:.2f}',(20,70+i*30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        goodbye, moving, openness = detect_goodbye(features,now)
        if goodbye:
            label = 'GOODBYE'
            message = messages[label]
        elif moving:
            label = 'WAIT'
            message = 'Checking movement...'
        if openness is not None:
            cv2.putText(frame,f'Openness: {openness:.2f} | Wave: {wave_state}/4',(20,170),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,255,255),2)
        color = (0,255,0) if label in messages else (0,255,255) if label == 'WAIT' else (0,0,255)
        cv2.putText(frame,message,(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.9,color,2)
        speak_sign(label,now)
        if pygame.mixer.music.get_busy():
            cv2.putText(frame,'Speaking...',(20,frame.shape[0]-30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2)
        cv2.imshow('Hand Sign to Speech',frame)
        if cv2.waitKey(1)&0xFF == ord('q'):
            break
finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    pygame.mixer.quit()