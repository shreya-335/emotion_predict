import cv2
import numpy as np
import joblib
import mediapipe as mp

# Load models
scaler     = joblib.load('models/scaler.pkl')
lda        = joblib.load('models/lda_model.pkl')
classifier = joblib.load('models/classifier.pkl')

mp_face_mesh = mp.solutions.face_mesh
face_mesh    = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH     = [61, 291, 13, 14]
LEFT_BROW = [70, 63, 105, 66, 107]
RIGHT_BROW= [336, 296, 334, 293, 300]

STATE_LABELS = {0: 'Happy 😊', 1: 'Neutral 😐', 2: 'Frustrated 😤'}
STATE_COLORS = {0: (0,200,100), 1: (200,200,0), 2: (0,60,200)}

# Game adaptation rules
GAME_ACTIONS = {
    0: "Increase difficulty!",
    1: "Maintain current level",
    2: "Reduce difficulty + take break"
}

def extract_rt(lm, w, h):
    def ear(indices):
        pts = [(lm[i].x*w, lm[i].y*h) for i in indices]
        A = np.linalg.norm(np.array(pts[1])-np.array(pts[5]))
        B = np.linalg.norm(np.array(pts[2])-np.array(pts[4]))
        C = np.linalg.norm(np.array(pts[0])-np.array(pts[3]))
        return (A+B)/(2*C+1e-6)
    def mar(indices):
        pts = [(lm[i].x*w, lm[i].y*h) for i in indices]
        return np.linalg.norm(np.array(pts[2])-np.array(pts[3])) / \
               (np.linalg.norm(np.array(pts[0])-np.array(pts[1]))+1e-6)
    def brow(b_idx, e_idx):
        by = np.mean([lm[i].y*h for i in b_idx])
        ey = np.mean([lm[i].y*h for i in e_idx])
        return ey - by

    le, re = ear(LEFT_EYE), ear(RIGHT_EYE)
    lb, rb = brow(LEFT_BROW, LEFT_EYE), brow(RIGHT_BROW, RIGHT_EYE)
    feats  = [(le+re)/2, mar(MOUTH), (lb+rb)/2, le, re, lb, rb]
    for i in range(68):
        feats.extend([lm[i].x, lm[i].y])
    return np.array(feats)

cap = cv2.VideoCapture(0)
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    h, w = frame.shape[:2]
    rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res  = face_mesh.process(rgb)

    state_text  = "No face detected"
    action_text = ""
    color       = (128,128,128)

    if res.multi_face_landmarks:
        lm    = res.multi_face_landmarks[0].landmark
        feats = extract_rt(lm, w, h).reshape(1, -1)

        feats_sc  = scaler.transform(feats)
        feats_lda = lda.transform(feats_sc)
        pred      = classifier.predict(feats_lda)[0]
        proba     = classifier.predict_proba(feats_lda)[0]

        state_text  = STATE_LABELS[pred]
        action_text = GAME_ACTIONS[pred]
        color       = STATE_COLORS[pred]

        # Confidence bar
        conf = proba[pred]
        bar_w = int(conf * 200)
        cv2.rectangle(frame, (10, 80), (10+bar_w, 100), color, -1)
        cv2.rectangle(frame, (10, 80), (210, 100), (200,200,200), 2)
        cv2.putText(frame, f'Conf: {conf*100:.0f}%',
                    (220, 97), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    # Overlay
    cv2.rectangle(frame, (0, 0), (w, 60), (30,30,30), -1)
    cv2.putText(frame, f'State: {state_text}',
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    if action_text:
        cv2.putText(frame, f'Game: {action_text}',
                    (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    cv2.imshow('Adaptive Gaming LDA - Real Time', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()