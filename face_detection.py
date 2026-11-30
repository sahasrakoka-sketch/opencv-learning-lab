
import os
import cv2
import sys
from urllib.request import urlretrieve


# ======================== Download ONNX Model ========================

model_url = (
    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

model_path = os.path.join(os.getcwd(), "face_detection_yunet.onnx")

if not os.path.exists(model_path):
    print("Downloading YuNet face detection model...")
    urlretrieve(model_url, model_path)
    print("Model downloaded successfully.")

# ==================================================================


# ======================== Camera Source =============================

s = 0

if len(sys.argv) > 1:
    s = sys.argv[1]

if isinstance(s, str) and s.isdigit():
    s = int(s)

source = cv2.VideoCapture(s)

if not source.isOpened():
    print("Error: Could not open camera or video source.")
    sys.exit()

# ==================================================================


# ======================== Window Setup ==============================

win_name = "Camera Preview"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

# ==================================================================


# ======================== Load YuNet Model ==========================

confidence_threshold = 0.5

detector = cv2.FaceDetectorYN.create(
    model_path,
    "",
    (320, 320),
    confidence_threshold,
    0.3,
    5000
)

# ==================================================================


# ======================== Face Detection ============================

try:
    while True:

        if cv2.waitKey(1) == 27:  # ESC key
            break

        has_frame, frame = source.read()

        if not has_frame:
            print("No frame received.")
            break

        frame = cv2.flip(frame, 1)

        frame_height, frame_width = frame.shape[:2]

        # Update detector input size to match current frame
        detector.setInputSize((frame_width, frame_height))

        # Run face detection
        _, faces = detector.detect(frame)

        if faces is not None:

            for face in faces:

                # Bounding box coordinates
                x = int(face[0])
                y = int(face[1])
                w = int(face[2])
                h = int(face[3])

                confidence = float(face[-1])

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                label = "Confidence: %.4f" % confidence

                label_size, base_line = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    1
                )

                # Draw label background
                cv2.rectangle(
                    frame,
                    (x, y - label_size[1]),
                    (x + label_size[0], y + base_line),
                    (255, 255, 255),
                    cv2.FILLED
                )

                # Draw label text
                cv2.putText(
                    frame,
                    label,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    1
                )

        # Display frame
        cv2.imshow(win_name, frame)

finally:
    source.release()
    cv2.destroyAllWindows()

# ==================================================================
