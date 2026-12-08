Hand Gesture Recognition to Arabic Speech

A real-time hand gesture recognition prototype developed using Python, MediaPipe, and OpenCV to convert selected hand gestures into spoken Arabic.

Project Overview

This project demonstrates how pre-trained AI models can be combined with traditional algorithms to develop a functional gesture recognition system without additional model training.

The prototype supports four gestures:

- WATER
- HELP
- STOP
- GOODBYE

Technical Approach

1. Hand Landmark Detection

MediaPipe is used to detect and track 21 hand landmarks in real time. Each landmark is represented by three coordinates (X, Y, Z).

2. Static Gesture Recognition — Template Matching

- Record reference hand landmarks.
- Store reference templates in a JSON file.
- Normalize landmark coordinates.
- Calculate the Euclidean distance between live landmarks and stored templates.
- Select the closest matching template.
- Apply a matching threshold to reject unknown gestures.

3. Dynamic Gesture Recognition — Finite State Machine (FSM)

Dynamic gestures are recognized by analyzing movement over time rather than relying on a single hand pose.

The algorithm calculates the average distance between the fingertips and the wrist to identify two states: OPEN and BENT.

The GOODBYE gesture is recognized by tracking a predefined sequence of transitions between these states within a specified time window.

4. Speech Generation

- gTTS: Generates Arabic audio files.
- Pygame: Plays the corresponding audio after successful gesture recognition.

Audio files are generated in advance, allowing offline playback during recognition.

Technologies Used

- Python
- MediaPipe
- OpenCV
- NumPy
- gTTS
- Pygame
- JSON

Installation

Clone the repository:

git clone https://github.com/ehsan307hussain/hand-gesture-to-arabic-speech.git
cd hand-gesture-to-arabic-speech

Create a virtual environment:

python3 -m venv .venv
source .venv/bin/activate

Install the required dependencies:

pip install -r requirements.txt

Run the application:

Gesture Calibration and Template Setup

For better recognition accuracy, it is recommended to record your own reference hand gestures before running the application.

Run:

python save_templates.py

Position your hand in front of the camera and press the corresponding key to record each gesture:

- 1: WATER
- 2: HELP
- 3: STOP
- Q: Exit

The recorded hand landmark coordinates will be saved in "templates.json".

The GOODBYE gesture does not require a reference template because it is recognized dynamically using a Finite state Machine

Run the Application

After recording the reference gestures, run:

python sign_to_speech.py

Perform the supported gestures in front of the camera. Once a gesture is successfully recognized, the corresponding Arabic audio will be played.

Press Q to exit the application.

Project Limitations

This project is an educational proof of concept rather than a complete sign language translation system.

It supports a limited number of gestures, and recognition performance may vary depending on lighting conditions, hand orientation, and individual differences in gesture execution.

Future Improvements

- Machine Learning-based gesture classification.
- LSTM networks for complex dynamic gesture recognition.
- Support for a larger gesture vocabulary.
- Body pose and facial expression tracking.
- Training and evaluation using diverse datasets.

Author

Ehsan Hussain

Developed as an educational project exploring practical applications of Artificial Intelligence, Computer Vision, and Python programming.


Copyright © 2026 Ehsan Hussain. All rights reserved.

This project is available for personal, non-commercial educational use under the Educational Use License.

Commercial use and redistribution require prior written permission from the author.

See the "LICENSE" (LICENSE) file for full terms.
