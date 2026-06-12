import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image
import tempfile

st.set_page_config(page_title="Air Canvas", layout="wide")

st.title(" Air Canvas")
st.write("Draw in the air using your index finger.")

clear = st.button("🗑 Clear Canvas")
save = st.button(" Save Drawing")

FRAME_WINDOW = st.image([])

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

if "canvas" not in st.session_state:
    st.session_state.canvas = np.zeros((480, 640, 3), dtype=np.uint8)

if clear:
    st.session_state.canvas = np.zeros((480, 640, 3), dtype=np.uint8)

prev_x = None
prev_y = None

run = st.checkbox("Start Camera")

if run:
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            st.warning("Camera not detected.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                h, w, c = frame.shape

                x = int(hand_landmarks.landmark[8].x * w)
                y = int(hand_landmarks.landmark[8].y * h)

                cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

                if prev_x is None:
                    prev_x, prev_y = x, y

                cv2.line(
                    st.session_state.canvas,
                    (prev_x, prev_y),
                    (x, y),
                    (255, 0, 0),
                    5
                )

                prev_x, prev_y = x, y

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        else:
            prev_x = None
            prev_y = None

        combined = cv2.addWeighted(
            frame,
            0.7,
            st.session_state.canvas,
            1,
            0
        )

        FRAME_WINDOW.image(
            cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
        )

    cap.release()

if save:
    filename = "drawing.png"

    cv2.imwrite(
        filename,
        st.session_state.canvas
    )

    with open(filename, "rb") as file:
        st.download_button(
            "Download Drawing",
            file,
            file_name="drawing.png",
            mime="image/png"
        )