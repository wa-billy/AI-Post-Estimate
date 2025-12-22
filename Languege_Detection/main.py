import cv2 as cv
import numpy as np

from Languege_Detection.ELEMENT.style_landmark import mp_holistic, draw_style_landmarks
from Languege_Detection.ELEMENT.extract_point import extract_keypoints
from train_lstm import model
from Languege_Detection.ELEMENT.setup_dir import actions
from Languege_Detection.ELEMENT.prob import prob_viz, colors

# New Detection Variables
sequence = []
sentence = []
threshold = 0.4

cap = cv.VideoCapture(0)
# Set mediapipe model
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5,
                          model_complexity=1,
                          enable_segmentation=True) as holistic:
    while cap.isOpened():
        # Read Feed
        ret, frame = cap.read()

        # Make detections
        image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        image.flags.writeable = False

        results = holistic.process(image)

        image.flags.writeable = True
        image = cv.cvtColor(image, cv.COLOR_RGB2BGR)

        # Draw landmarks
        draw_style_landmarks(image, results)

        # Presdicts Logic
        keypoints = extract_keypoints(results)
        sequence.insert(0, keypoints)   
        sequence = sequence[:30]

        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0))[0]
            # print(actions[np.argmax(res)])
        
        # Viz Logic
        if res[np.argmax(res)] > threshold:
            if len(sentence) > 0:
                if actions[np.argmax(res)] != sentence[-1]:
                    sentence.append(actions[np.argmax(res)])
            else:
                sentence.append(actions[np.argmax(res)])

        if len(sentence) >= 1:
            sentence = sentence[-1:]

        # Viz probability
        image = prob_viz(res, actions, image, colors)

        cv.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
        cv.putText(image, '  '.join(sentence), (3, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv.LINE_AA)
        
        print(sentence)

        # Show to screen
        cv.imshow("CAM", image)

        # Gracefully Break
        if cv.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv.destroyAllWindows()