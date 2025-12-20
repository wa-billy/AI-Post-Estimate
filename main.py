import cv2 as cv
import mediapipe as mp
import numpy as np

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='google.protobuf.symbol_database')

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    a = np.array(a) # First
    b = np.array(b) # Mid
    c = np.array(c) # End

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle

cap = cv.VideoCapture(0)

# Curl counter variables
left_counter = 0
right_counter = 0

left_stage = None
right_stage = None

# Setup mediapipe isinstance
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()

        # Recolor image to RGB
        image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        image.flags.writeable = False

        # Make detections
        results = pose.process(image)

        # Recolor back to BGR
        image.flags.writeable = True
        image = cv.cvtColor(image, cv.COLOR_RGB2BGR)

        # Extract Landmarks
        try:
            landmarks = results.pose_landmarks.landmark

            # Get coordinates
            left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            
            right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
            right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

            # Calculate angle
            left_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)

            # Visualize angle
            h, w, _ = image.shape
            cv.putText(image, str(left_angle),
                            tuple(np.multiply(left_elbow, [w, h]).astype(int)),
                             cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv.LINE_AA
                        )
            
            cv.putText(image, str(right_angle),
                            tuple(np.multiply(right_elbow, [w, h]).astype(int)),
                             cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv.LINE_AA
                        )
            
            # Curl Counter
            if left_angle > 160:
                left_stage = "Down"
            if left_angle < 30 and left_stage == 'Down':
                left_stage = "Up"
                left_counter += 1

            if right_angle > 160:
                right_stage = "Down"
            if right_angle < 30 and right_stage == 'Down':
                right_stage = "Up"
                right_counter += 1
            
        except:
            pass

        # render Curl Counter
        # Setup status box
        # cv.rectangle(image, (384, 0), (510, 128), (255, 255, 255), 3)
        # cv.rectangle(image, (-1, -1), (255, 73), (245, 117, 16), -1)

        # Rep Data Left-Right
        cv.putText(image, 'Left', (10, 11),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)
        cv.putText(image, str(left_counter), (5, 65),
                   cv.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv.LINE_AA)
        
        cv.putText(image, 'Right', (h + 100, 11),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)
        cv.putText(image, str(right_counter), (h + 90, 65),
                   cv.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv.LINE_AA)

        # Stage Data
        # cv.putText(image, 'STAGE', (65, 12),
        #            cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)
        # cv.putText(image, stage, (60, 60),
        #            cv.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv.LINE_AA)

        # Render detections
        mp_draw.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                               mp_draw.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                               mp_draw.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
                               )

        cv.imshow('Mediapipe Feed', image)

        if cv.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv.destroyAllWindows()