import cv2
import numpy as np
import mediapipe as mp
from deepface import DeepFace
import time
import threading
import os
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean, cosine
import matplotlib.pyplot as plt

# --- PREVENT TF OVERLOAD ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

class OptimizedDroneTracker:
    def __init__(self, target_name, focal_length=600):
        self.name = target_name
        self.base_path = f"./targets/{self.name}"
        self.emb_path = os.path.join(self.base_path, "aggregated_embeddings.npy")
        self.gait_path = os.path.join(self.base_path, "gait.npy")
        
        # Ensure directories exist
        os.makedirs(os.path.join(self.base_path, "images"), exist_ok=True)

        self.focal_length = focal_length
        self.known_shoulder_width = 0.45 
        
        # --- THREADING & STATE ---
        self.lock = threading.Lock()
        self.state = "UNAUTHORIZED" 
        self.face_verify_thread = None
        self.gait_verify_thread = None
        self.last_verify_time = 0
        self.verify_cooldown = 1.0  
        self.search_start_time = 0
        
        # --- TARGET DATA ---
        self.master_embedding = self._load_or_generate_embeddings()
        self.enrolled_gait = self._load_enrolled_gait()
        self.current_gait_buffer = []
        self.gait_threshold = 30.0 
        self.knee_angle_smooth = 0
        
        # --- PHYSICS & KALMAN ---
        self.last_dist, self.velocity = 0, 0
        self.last_time = time.time()
        self.initialized = False
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03

        # MediaPipe Setup
        self.mp_pose = mp.solutions.pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)

    def _load_or_generate_embeddings(self):
        """Loads master embedding or aggregates from raw images."""
        if os.path.exists(self.emb_path):
            print(f"[SYSTEM] Loading existing master embedding for {self.name}")
            return np.load(self.emb_path)
        
        img_dir = os.path.join(self.base_path, "images")
        image_files = [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))]
        
        if not image_files:
            print(f"[WARN] No images found for {self.name}. Face verification will fail.")
            return None

        print(f"[SYSTEM] Generating master embedding from {len(image_files)} images...")
        embeddings = []
        for img in image_files:
            try:
                res = DeepFace.represent(img, model_name="FaceNet", enforce_detection=True)
                embeddings.append(res[0]["embedding"])
            except: continue
        
        if embeddings:
            master = np.mean(embeddings, axis=0)
            np.save(self.emb_path, master)
            return master
        return None

    def _load_enrolled_gait(self):
        if os.path.exists(self.gait_path):
            return np.load(self.gait_path).tolist()
        return []

    def _async_verify_face(self, face_img):
        """Aggregated Embedding comparison using Cosine Similarity."""
        if self.master_embedding is None: return
        try:
            res = DeepFace.represent(face_img, model_name="FaceNet", enforce_detection=False)
            live_emb = res[0]["embedding"]
            similarity = cosine(live_emb, self.master_embedding)
            
            
            if similarity > 0.4: # Confidence threshold
                with self.lock:
                    if self.state in ["UNAUTHORIZED", "SEARCHING"]:
                        print(f"[SYSTEM] {self.name} Verified (Sim: {similarity:.2f})")
                        self.state = "ENROLLING" if not self.enrolled_gait else "LOCKED"
        except: pass

    def _async_verify_gait(self, live_gait):
        """Background DTW verification to prevent UI lag."""
        try:
            d, _ = fastdtw(self.enrolled_gait, live_gait, dist=euclidean)
            normalized_d = d / len(self.enrolled_gait)
            if normalized_d > self.gait_threshold:
                with self.lock:
                    print(f"[WARN] Gait Mismatch: {normalized_d:.1f}")
                    self.state = "SEARCHING"
                    self.search_start_time = time.time()
        except: pass

    def get_smoothed_knee_angle(self, lm):
        try:
            # 24: Hip, 26: Knee, 28: Ankle
            hip = np.array([lm[24].x, lm[24].y, lm[24].z])
            knee = np.array([lm[26].x, lm[26].y, lm[26].z])
            ankle = np.array([lm[28].x, lm[28].y, lm[28].z])
            v1, v2 = hip - knee, ankle - knee
            cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            angle = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
            self.knee_angle_smooth = (0.3 * angle) + (0.7 * self.knee_angle_smooth)
            return self.knee_angle_smooth
        except: return 0

    def process_frame(self, frame):
        h, w, _ = frame.shape
        results = self.mp_pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cx, cy = 0, 0
        curr_t = time.time()
        
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            # --- PHYSICS & DISTANCE ---
            w_px = np.linalg.norm([lm[11].x*w - lm[12].x*w, lm[11].y*h - lm[12].y*h])
            h_px = np.linalg.norm([lm[11].x*w - lm[23].x*w, lm[11].y*h - lm[23].y*h])
            eff_size = max(w_px, h_px * 0.6)
            dist = (self.known_shoulder_width * self.focal_length) / eff_size if eff_size > 10 else self.last_dist
            
            dt = curr_t - self.last_time
            if dt > 0: self.velocity = (dist - self.last_dist) / dt
            self.last_dist, self.last_time = dist, curr_t

            # --- KALMAN ---
            cx, cy = int((lm[11].x + lm[12].x) / 2 * w), int((lm[11].y + lm[23].y) / 2 * h)
            if not self.initialized:
                self.kf.statePost = np.array([[cx], [cy], [0], [0]], dtype=np.float32)
                self.initialized = True
            self.kf.correct(np.array([[np.float32(cx)], [np.float32(cy)]]))
            self.kf.predict()

            # --- STATE MACHINE ---
            angle = self.get_smoothed_knee_angle(lm)
            with self.lock:
                if self.state in ["UNAUTHORIZED", "SEARCHING"]:
                    if (curr_t - self.last_verify_time > self.verify_cooldown) and \
                       (self.face_verify_thread is None or not self.face_verify_thread.is_alive()):
                        
                        nx, ny = int(lm[0].x * w), int(lm[0].y * h)
                        bs = int(eff_size * 0.6)
                        crop = frame[max(0,ny-bs):min(h,ny+bs), max(0,nx-bs):min(w,nx+bs)].copy()
                        if crop.size > 1000:
                            self.last_verify_time = curr_t
                            self.face_verify_thread = threading.Thread(target=self._async_verify_face, args=(crop,), daemon=True)
                            self.face_verify_thread.start()

                elif self.state == "ENROLLING":
                    self.enrolled_gait.append(angle)
                    if len(self.enrolled_gait) >= 60:
                        np.save(self.gait_path, np.array(self.enrolled_gait))
                        self._save_gait_plot()
                        self.state = "LOCKED"

                elif self.state == "LOCKED":
                    self.current_gait_buffer.append(angle)
                    if len(self.current_gait_buffer) > 60: self.current_gait_buffer.pop(0)
                    if len(self.current_gait_buffer) == 60 and (self.gait_verify_thread is None or not self.gait_verify_thread.is_alive()):
                        self.gait_verify_thread = threading.Thread(target=self._async_verify_gait, args=(self.current_gait_buffer.copy(),), daemon=True)
                        self.gait_verify_thread.start()
        else:
            if self.initialized:
                pred = self.kf.predict()
                cx, cy = int(pred[0].item()), int(pred[1].item())
            with self.lock:
                if self.state == "LOCKED": 
                    self.state = "SEARCHING"
                    self.search_start_time = curr_t
            self.last_dist = 0

        return self.state, (cx, cy), self.last_dist, self.velocity

    def _save_gait_plot(self):
        plt.figure(figsize=(6,3))
        plt.plot(self.enrolled_gait)
        plt.title(f"Gait Signature: {self.name}")
        plt.savefig(os.path.join(self.base_path, "image_of_gait.png"))
        plt.close()

# --- MAIN LOOP ---
if __name__ == "__main__":
    tracker = OptimizedDroneTracker("Joshi") 
    cap = cv2.VideoCapture(0) 

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        state, center, dist, vel = tracker.process_frame(frame)
        
        # UI Colors
        color = (0, 255, 0) if state == "LOCKED" else (0, 165, 255) if state == "ENROLLING" else (0, 255, 255) if state == "SEARCHING" else (0, 0, 255)
        
        if center != (0,0):
            cv2.drawMarker(frame, center, color, cv2.MARKER_CROSS, 30, 2)
            cv2.putText(frame, f"LOCK: {tracker.name}", (center[0]-40, center[1]-40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # HUD Info Box
        cv2.rectangle(frame, (10, 10), (250, 100), (0,0,0), -1)
        cv2.putText(frame, f"STATUS: {state}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"RANGE : {dist:.1f}m", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(frame, f"SPEED : {abs(vel):.1f}m/s", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        cv2.imshow("Optimized Drone HUD", frame)
        if cv2.waitKey(1) == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()