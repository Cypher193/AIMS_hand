import cv2 as cv
import os

# 1. Setup Camera
cap = cv.VideoCapture(0)
current_gesture="none"
pa=os.path.join(r"C:\Users\joshi\learning\drone\data",current_gesture)
 
if not os.path.exists(pa):
    os.mkdir(pa)

x1, y1 = 150, 30
x2, y2 = 507, 387

print("Press 'c' to capture. Press 'q' to quit.")

file_count=int(len(os.listdir(pa)))
while True:
    ret, frame = cap.read()
    if not ret:
        continue
    
    # Pre-processing
    frame = cv.resize(frame, (1280, 720))
    frame = cv.flip(frame, 1)
    
    # Create display copy so green box isn't in the saved photo
    display_frame = frame.copy()
    cv.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    cv.imshow("Video Frame", display_frame)    

    key_pressed = cv.waitKey(1) & 0xFF        
    if key_pressed == ord('c'):
        # Updated Crop to match the 7% larger area
        img_crop = frame[y1:y2, x1:x2]
        
        # Name and save
        # file_count = len([f for f in os.listdir('.') if f.endswith('.jpg')])
        file_count+=1
        img_name = f"img_{file_count}.jpg"
        img_name = os.path.join(pa, img_name)
        cv.imwrite(img_name, img_crop)
        
        print(f"Captured: {img_name} | Size: {img_crop.shape[1]}x{img_crop.shape[0]}")
        
    if key_pressed == ord('q'):
        break 

cap.release()
cv.destroyAllWindows()