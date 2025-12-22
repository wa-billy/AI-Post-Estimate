import cv2 as cv
import numpy as np
import os
from matplotlib import pyplot as plt
import time 
import mediapipe as mp
from Languege_Detection.ELEMENT.style_landmark import draw_style_landmarks
from Languege_Detection.ELEMENT.setup_dir import actions, no_sequences, sequences_length, DATA_PATH
from Languege_Detection.ELEMENT.extract_point import extract_keypoints

from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.callbacks import TensorBoard
from Languege_Detection.ELEMENT.setup_dir import actions
from Languege_Detection.ELEMENT.preprocess import x_test, x_train, y_test, y_train

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

cap = cv.VideoCapture(0)
# Set mediapipe model
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5,
                          model_complexity=1,
                          enable_segmentation=True) as holistic:
    
    # NEW Loop
    # Loop through actions
    for action in actions:
        # Loop through sequence aka videos
        for sequence in range(no_sequences):
            # Loop through video Length aka sequence Length
            for frame_num in range(sequences_length):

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

                # NEW Apply wait Logic
                if frame_num == 0:
                    cv.putText(image, 'STARTING COLLECTION', (120, 200),
                               cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4, cv.LINE_AA)
                    cv.putText(image, 'Collecting frames for {} Video Number {}'.format(action, sequence), (15, 12),
                               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv.LINE_AA)
                    
                    cv.imshow("CAM", image)
                    cv.waitKey(2000)
                else:
                    cv.putText(image, 'Collecting frames for {} Video Number {}'.format(action, sequence), (15, 12),
                               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv.LINE_AA)
                    
                    cv.imshow("CAM", image)
                
                # NEW Export keypoints
                keypoints = extract_keypoints(results)
                npy_path =  os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                np.save(npy_path, keypoints)

                # Show to screen

                # Gracefully Break
                if cv.waitKey(10) & 0xFF == ord('q'):
                    break

cap.release()
cv.destroyAllWindows()

log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)

model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 1662)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

model.fit(x_train, y_train, epochs=2000, callbacks=tb_callback)

model.predict(x_test)

model.save('action.h5')

