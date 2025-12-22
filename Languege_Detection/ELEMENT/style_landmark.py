import mediapipe as mp  

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

def draw_style_landmarks(image, results):

    # Style
    point_spec = mp_drawing.DrawingSpec(thickness=0, circle_radius=0, color=(0, 0, 0))
    line_spec_white = mp_drawing.DrawingSpec(thickness=1, color=(255, 255, 255))

    # Draw face connections
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
                              point_spec,
                              line_spec_white) 
    # Draw pose connections       
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                              point_spec,
                              line_spec_white)      
    # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              point_spec,
                              line_spec_white)   
    # Draw right hand connections
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              point_spec,
                              line_spec_white)  