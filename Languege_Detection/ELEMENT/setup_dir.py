import os 
import numpy as np

# Path for export data, numpy arrays
DATA_PATH = os.path.join('MP_DATA')

# Actions that we try to detect
actions = np.array(['respect', 'fuck', 'iloveyou'])

# 30 Videos worth of data
no_sequences = 30

# Viders are going to be frames in length
sequences_length = 30

for action in actions:
    for sequence in range(no_sequences):
        try:
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
        except:
            pass