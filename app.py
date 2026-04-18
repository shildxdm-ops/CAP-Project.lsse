import streamlit as st
import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# --- INITIALIZATION ---
st.set_page_config(page_title="Cognitive Action Platform", layout="wide")

# MediaPipe Solutions
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
face_detection = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# UI Design
st.title("🧠 Cognitive Action Platform (CAP)")
st.markdown("### *Next-Gen AI Interface for Security, Health, and Interaction*")
st.sidebar.header("System Configuration")
show_mesh = st.sidebar.checkbox("Show Tracking Mesh", value=True)

# Layout Columns
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Vision Intelligence")
    FRAME_WINDOW = st.image([])

with col2:
    st.subheader("Cognitive Logs")
    status_box = st.empty()
    st.markdown("---")
    privacy_indicator = st.empty()
    posture_indicator = st.empty()
    light_indicator = st.empty()

# --- MAIN ENGINE ---
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 1. PRIVACY GUARD LOGIC
    face_results = face_detection.process(rgb_frame)
    if face_results.detections:
        face_count = len(face_results.detections)
        if face_count > 1:
            privacy_indicator.error(f"🚨 PRIVACY BREACH: {face_count} People Detected")
            frame = cv2.GaussianBlur(frame, (99, 99), 0) # Blurs the screen
        else:
            privacy_indicator.success("🔒 Privacy Status: Secure")
            
            # 2. POSTURE CHECK (Logic: Head Y-axis position)
            for detection in face_results.detections:
                y_pos = detection.location_data.relative_bounding_box.ymin
                if y_pos > 0.25: # Head is too low
                    posture_indicator.warning("🪑 Health: Bad Posture (Sit Up)")
                else:
                    posture_indicator.success("💪 Health: Good Posture")

    # 3. AMBIENT LIGHT SENSING
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    if brightness < 80:
        light_indicator.info("🌙 UI Mode: Dark (Eye-Protection On)")
    else:
        light_indicator.success("☀️ UI Mode: Light (Optimal)")

    # 4. GESTURE CONTROL LOGIC
    hand_results = hands.process(rgb_frame)
    if hand_results.multi_hand_landmarks:
        for handLms in hand_results.multi_hand_landmarks:
            if show_mesh:
                mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            
            # Gesture: Index Finger Up = Scroll Up
            index_tip = handLms.landmark[8]
            if index_tip.y * h < h/2:
                status_box.code("Action: Scrolling Up...")
                pyautogui.scroll(15)

    # Rendering to Streamlit
    FRAME_WINDOW.image(frame, channels="BGR")

cap.release()