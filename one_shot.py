from deepface import DeepFace
import cv2

# 1. Take your reference images (The person you want to track)
# Save these once as 'target.jpg'
reference_img_path = "target.jpg"

# 2. Start the tracking loop
cap = cv2.VideoCapture(0) # Or your drone stream

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    try:
        # verify() detects the face in the live frame using 'mediapipe'
        # and compares its embedding to 'target.jpg'
        result = DeepFace.verify(
            img1_path = frame, 
            img2_path = reference_img_path, 
            detector_backend = 'mediapipe', # Fast and light for drones
            model_name = 'Facenet',         # High accuracy embeddings
            distance_metric = 'cosine'      # Best for embeddings comparison
        )

        # 3. Similarity Logic
        is_match = result['verified']
        distance = result['distance'] # Lower is more similar (0.0 to 1.0)

        if is_match:
            # Get the bounding box to "Track" the person
            face_obj = DeepFace.extract_faces(frame, detector_backend='mediapipe')[0]
            area = face_obj['facial_area']
            cv2.rectangle(frame, (area['x'], area['y']), 
                          (area['x']+area['w'], area['y']+area['h']), (0, 255, 0), 2)
            cv2.putText(frame, f"MATCH: {1-distance:.2%}", (area['x'], area['y']-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    except ValueError:
        # This happens if no face is detected in the frame
        pass

    cv2.imshow('Drone Face Tracking', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()