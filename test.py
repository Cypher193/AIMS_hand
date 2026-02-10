import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- CONFIGURATION ---
MODEL_PATH = 'gesture_recognizer.task'
WINDOW_NAME = "MediaPipe Multi-Gesture"
SCALE_FACTOR = 1.5  # Increase this to make the window larger (e.g., 2.0)

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=4  # Set maximum number of hands to detect
)

# Start Video Capture
cap = cv2.VideoCapture(0)

with GestureRecognizer.create_from_options(options) as recognizer:
    while cap.isOpened():
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        if not ret: break
        # 1. Resize Frame for Larger Window
        frame = cv2.resize(frame, None, fx=SCALE_FACTOR, fy=SCALE_FACTOR, interpolation=cv2.INTER_LINEAR)
        h, w, _ = frame.shape

        # 2. Process Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        
        result = recognizer.recognize_for_video(mp_image, timestamp)

        # 3. Draw Results for Multiple Hands
        if result.gestures:
            # Loop through each detected hand
            for i, gesture_list in enumerate(result.gestures):
                # Get the gesture name
                gesture_name = gesture_list[0].category_name
                
                # Get the landmarks for this specific hand to find drawing coordinates
                if i < len(result.hand_landmarks):
                    landmarks = result.hand_landmarks[i]
                    
                    # Get the coordinate of the "Wrist" (Landmark 0) to place the text
                    # Alternatively, use the Middle Finger MCP (Landmark 9) for centering
                    wrist = landmarks[0]
                    text_x = int(wrist.x * w)
                    text_y = int(wrist.y * h) + 30 # Offset slightly below the hand

                    # Draw the caption near the hand
                    cv2.putText(frame, f"Hand {i+1}: {gesture_name}", (text_x, text_y), 
                                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 0), 2)
                    
                    # Optional: Draw a small dot on the wrist for reference
                    cv2.circle(frame, (text_x, int(wrist.y * h)), 5, (255, 0, 0), -1)

        # 4. Display
        cv2.imshow(WINDOW_NAME, frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()