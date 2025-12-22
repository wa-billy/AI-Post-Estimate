import cv2 as cv
from matplotlib import pyplot as plt
from Languege_Detection.ELEMENT.preprocess import res
from Languege_Detection.ELEMENT.setup_dir import actions
from main import image

colors = [(245, 117, 16), (117, 245, 16), (16, 117, 245)]
def prob_viz(res, actions, input_frame, colors):
    output_frame = input_frame.copy()
    for num, prob in enumerate(res):
        cv.rectangle(output_frame, (0, 60+num*40), (int(prob*100), 90+num*40), colors[num], -1)
        cv.putText(output_frame, actions[num], (0, 85+num*40), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv.LINE_AA)

    return output_frame

plt.imshow(prob_viz(res, actions, image, colors))