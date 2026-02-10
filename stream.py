import cv2
import zmq
import base64

context = zmq.Context()
socket = context.socket(zmq.PUB)
socket.bind("tcp://*:5555") 

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Camera not accessible")
    exit()

print("✅ Camera streaming started")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Encode frame as JPEG
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])

    # Send as base64 to keep it simple
    jpg_as_text = base64.b64encode(buffer)

    socket.send(jpg_as_text)

    if cv2.waitKey(1) == 27:
        break

cap.release()
socket.close()
context.term()
