import cv2
import numpy as np
import mediapipe as mp
from deepface import DeepFace
import time
import threading
import os
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

class OptimizedDroneTracker:
    def __init__(self, target_face_path, focal_length=600):
        # --- VALIDATION ---
        if not os.path.exists(target_face_path):
            print(f"[WARNING] '{target_face_path}' not found! Creating dummy for testing.")
            dummy = np.zeros((200, 200, 3), dtype=np.uint8)
            cv2.putText(dummy, "FACE", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.imwrite(target_face_path, dummy)

        self.target_face = target_face_path
        self.focal_length = focal_length
        self.known_shoulder_width = 0.45  # meters
        
        # --- THREADING & STATE ---
        self.lock = threading.Lock()
        self.state = "UNAUTHORIZED" # States: UNAUTHORIZED, ENROLLING, LOCKED, SEARCHING
        self.face_verify_thread = None
        self.last_verify_time = 0
        self.verify_cooldown = 1.0  # Check face every 1 second max
        self.search_start_time = 0  # Timer for SEARCHING state
        
        # --- GAIT METRICS ---
        self.enrolled_gait = []      # The "password" (walking pattern)
        self.current_gait_buffer = [] # The live input
        self.gait_threshold = 30.0   # Slightly looser threshold for robustness
        self.dtw_counter = 0         # To limit DTW checks
        self.knee_angle_smooth = 0   # For EMA smoothing
        
        # --- PHYSICS ---
        self.last_dist = 0
        self.last_time = time.time()
        self.velocity = 0
        self.initialized = False     # Flag for Kalman startup
        
        # --- KALMAN FILTER ---
        # State: [x, y, dx, dy] -> Measurement: [x, y]
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03

        # --- MODEL WARMUP ---
        # DeepFace is NOT thread-safe for initial loading. Load it here.
        print("[SYSTEM] Warming up AI models (VGG-Face)...")
        try:
            # We run a dummy verify to force TensorFlow to initialize the graph
            DeepFace.build_model("FaceNet")  # Build the model to load weights
            print("[SYSTEM] AI Models Ready.")
        except Exception as e:
            print(f"[WARN] DeepFace warmup warning: {e}")

        # MediaPipe Setup
        self.mp_pose = mp.solutions.pose.Pose(
            min_detection_confidence=0.7, 
            min_tracking_confidence=0.7,
            model_complexity=1
        )

    def _async_verify_face(self, face_img):
        """Background worker for face verification."""
        try:
            if face_img.size == 0: return

            # DeepFace.verify handles BGR/RGB internally usually, but passing path is safer or numpy array
            result = DeepFace.verify(
                img1_path=face_img, 
                img2_path=self.target_face, 
                model_name="VGG-Face", 
                enforce_detection=False, 
                silent=True,
                detector_backend="opencv" # Faster backend for crops
            )
            
            if result['verified']:
                with self.lock:
                    if self.state == "UNAUTHORIZED":
                        print("[SYSTEM] Face Verified. Starting Enrollment.")
                        self.state = "ENROLLING"
                        self.enrolled_gait = [] 
                    
                    elif self.state == "SEARCHING":
                        print("[SYSTEM] Target Re-acquired via Face. Locking.")
                        self.state = "LOCKED"
                        # We do NOT clear gait here, we assume it's the same person
                        
        except Exception as e:
            # print(f"[ERROR] Verify failed: {e}")
            pass

    def get_smoothed_knee_angle(self, lm):
        """Calculates 3D knee angle with EMA smoothing and zero-division protection."""
        # 24: Hip, 26: Knee, 28: Ankle
        try:
            hip = np.array([lm[24].x, lm[24].y, lm[24].z])
            knee = np.array([lm[26].x, lm[26].y, lm[26].z])
            ankle = np.array([lm[28].x, lm[28].y, lm[28].z])
            
            # Vectors
            v1 = hip - knee
            v2 = ankle - knee
            
            # Norms with safety check
            norm_v1 = np.linalg.norm(v1)
            norm_v2 = np.linalg.norm(v2)
            
            if norm_v1 < 0.01 or norm_v2 < 0.01:
                return self.knee_angle_smooth # Return last known good value
            
            # Cosine rule for angle
            cosine_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
            angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
            
            # EMA Smoothing (Alpha = 0.3)
            self.knee_angle_smooth = (0.3 * angle) + (0.7 * self.knee_angle_smooth)
            return self.knee_angle_smooth
        except Exception:
            return 0

    def process_frame(self, frame):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.mp_pose.process(rgb)
        
        cx, cy = 0, 0
        current_time = time.time()
        
        # 1. POSE DETECTED
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            
            # --- MEASUREMENTS ---
            sh_l, sh_r = lm[11], lm[12]
            hip_l, hip_r = lm[23], lm[24]
            
            w_px = np.linalg.norm([sh_l.x*w - sh_r.x*w, sh_l.y*h - sh_r.y*h])
            h_px = np.linalg.norm([(sh_l.x+sh_r.x)/2*w - (hip_l.x+hip_r.x)/2*w, 
                                   (sh_l.y+sh_r.y)/2*h - (hip_l.y+hip_r.y)/2*h])
            
            effective_size = max(w_px, h_px * 0.6) 
            
            # Distance Logic
            if effective_size > 10:
                dist = (self.known_shoulder_width * self.focal_length) / effective_size
            else:
                dist = self.last_dist

            # Physics Logic
            dt = current_time - self.last_time
            if dt > 0:
                self.velocity = (dist - self.last_dist) / dt
            self.last_dist = dist
            self.last_time = current_time

            # --- KALMAN UPDATE ---
            cx = int((lm[11].x + lm[12].x + lm[23].x + lm[24].x) / 4 * w)
            cy = int((lm[11].y + lm[12].y + lm[23].y + lm[24].y) / 4 * h)

            if not self.initialized:
                self.kf.statePost = np.array([[cx], [cy], [0], [0]], dtype=np.float32)
                self.initialized = True
            
            self.kf.correct(np.array([[np.float32(cx)], [np.float32(cy)]]))
            prediction = self.kf.predict() # Update internal state

            # --- STATE MACHINE ---
            angle = self.get_smoothed_knee_angle(lm)

            with self.lock:
                # -----------------------
                # STATE: CHECKING FACE
                # -----------------------
                # Triggers if UNAUTHORIZED or SEARCHING (to regain lock)
                if self.state in ["UNAUTHORIZED", "SEARCHING"]:
                    # Check cooldown
                    if (current_time - self.last_verify_time > self.verify_cooldown) and \
                       (self.face_verify_thread is None or not self.face_verify_thread.is_alive()):
                        
                        nose_x, nose_y = int(lm[0].x * w), int(lm[0].y * h)
                        box_size = int(effective_size * 0.5) 
                        
                        y1, y2 = max(0, nose_y - box_size), min(h, nose_y + box_size)
                        x1, x2 = max(0, nose_x - box_size), min(w, nose_x + box_size)
                        face_crop = frame[y1:y2, x1:x2].copy()
                        
                        # Only verify if crop is decent size
                        if face_crop.shape[0] > 30 and face_crop.shape[1] > 30:
                            self.last_verify_time = current_time
                            self.face_verify_thread = threading.Thread(
                                target=self._async_verify_face, 
                                args=(face_crop,), 
                                daemon=True
                            )
                            self.face_verify_thread.start()

                    # Logic for SEARCHING timeout
                    if self.state == "SEARCHING":
                        if (current_time - self.search_start_time) > 5.0:
                            print("[ALERT] Search timeout. Target lost.")
                            self.state = "UNAUTHORIZED"

                # -----------------------
                # STATE: ENROLLING
                # -----------------------
                elif self.state == "ENROLLING":
                    self.enrolled_gait.append(angle)
                    if len(self.enrolled_gait) >= 60: # ~2 sec
                        print("[SYSTEM] Gait Enrolled. LOCKING TARGET.")
                        self.state = "LOCKED"

                # -----------------------
                # STATE: LOCKED
                # -----------------------
                elif self.state == "LOCKED":
                    self.current_gait_buffer.append(angle)
                    if len(self.current_gait_buffer) > 60:
                        self.current_gait_buffer.pop(0)
                        
                        self.dtw_counter += 1
                        if self.dtw_counter > 15: # Run DTW every ~15 frames
                            self.dtw_counter = 0
                            try:
                                d, _ = fastdtw(self.enrolled_gait, self.current_gait_buffer, dist=euclidean)
                                normalized_d = d / len(self.enrolled_gait)
                                
                                if normalized_d > self.gait_threshold:
                                    print(f"[WARN] Gait Drift: {normalized_d:.1f}. Searching...")
                                    self.state = "SEARCHING"
                                    self.search_start_time = time.time()
                            except Exception:
                                pass

        # 2. NO POSE DETECTED
        else:
            if self.initialized:
                # Use Kalman prediction
                prediction = self.kf.predict()
                # FIX: Use .item() to safely get float scalar then int
                cx, cy = int(prediction[0].item()), int(prediction[1].item())
            else:
                cx, cy = 0, 0
            
            # If we lose visual in LOCKED state, go to SEARCHING
            with self.lock:
                if self.state == "LOCKED":
                    self.state = "SEARCHING"
                    self.search_start_time = time.time()
                    
            self.last_dist = 0 

        return self.state, (cx, cy), self.last_dist, self.velocity

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    target_path = "target.jpg"
    
    # Ensure dependencies: pip install opencv-python numpy mediapipe deepface fastdtw scipy
    try:
        tracker = OptimizedDroneTracker(target_path)
        cap = cv2.VideoCapture(0)
        
        print("[INFO] Starting Tracker...")
        print("[INFO] Press 'q' to quit.")
        
        # while cap.isOpened():
        while True:    
            # print(f"[DEBUG] Frame captured: {frame.shape}")
            ret, frame = cap.read()
            if not ret: break
            state, center, dist, vel = tracker.process_frame(frame)
            
            # --- UI RENDERING ---
            # Colors (BGR)
            if state == "LOCKED":
                color = (0, 255, 0)       # Green
            elif state == "ENROLLING":
                color = (0, 165, 255)     # Orange
            elif state == "SEARCHING":
                color = (0, 255, 255)     # Yellow
            else:
                color = (0, 0, 255)       # Red (UNAUTHORIZED)
            
            # Draw Target Lock
            if center != (0,0):
                # Inner dot
                cv2.circle(frame, center, 5, color, -1)
                # Outer corners (HUD style)
                len_line = 20
                cv2.line(frame, (center[0]-len_line, center[1]-len_line), (center[0], center[1]-len_line), color, 2)
                cv2.line(frame, (center[0]-len_line, center[1]-len_line), (center[0]-len_line, center[1]), color, 2)
                
                cv2.line(frame, (center[0]+len_line, center[1]-len_line), (center[0], center[1]-len_line), color, 2)
                cv2.line(frame, (center[0]+len_line, center[1]-len_line), (center[0]+len_line, center[1]), color, 2)

                cv2.line(frame, (center[0]-len_line, center[1]+len_line), (center[0], center[1]+len_line), color, 2)
                cv2.line(frame, (center[0]-len_line, center[1]+len_line), (center[0]-len_line, center[1]), color, 2)

                cv2.line(frame, (center[0]+len_line, center[1]+len_line), (center[0], center[1]+len_line), color, 2)
                cv2.line(frame, (center[0]+len_line, center[1]+len_line), (center[0]+len_line, center[1]), color, 2)

            # Draw Data Box
            cv2.rectangle(frame, (10, 10), (280, 130), (0,0,0), -1)
            cv2.rectangle(frame, (10, 10), (280, 130), color, 2)
            
            cv2.putText(frame, f"STATUS: {state}", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"RANGE : {dist:.1f}m", (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(frame, f"SPEED : {vel:.1f}m/s", (25, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

            cv2.imshow("Drone HUD", frame)
            if cv2.waitKey(1) == ord('q'): break

    except Exception as e:
        print(f"CRASH: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if 'cap' in locals():
            cap.release()
        cv2.destroyAllWindows()