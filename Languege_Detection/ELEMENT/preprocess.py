from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from Languege_Detection.ELEMENT.setup_dir import actions, no_sequences, sequences_length, DATA_PATH
import os
import numpy as np

label_map = {label:num for num, label, in enumerate(actions)}
sequences, labels = [], []
for action in actions:
    for sequence in range(no_sequences):
        window = []
        for frame_num in range(sequences_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

x = np.array(sequences)
y = to_categorical().astype(int)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.05)

