"""
EdTech Adaptive Learning System — Main entry point v2
"""
import cv2
import numpy as np
import joblib
import mediapipe as mp
import sys, os
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from student_state        import StudentSession
from adaptation_engine import EdTechAdaptationEngine
from dashboard         import draw_hud

# ── Load models ───────────────────────────────────────────────────
print("Loading EdTech LDA models...")
scaler     = joblib.load('models/scaler.pkl')
selector   = joblib.load('models/selector.pkl')   # ← NEW
lda_model  = joblib.load('models/lda_model.pkl')
classifier = joblib.load('models/classifier.pkl')
metrics    = joblib.load('models/metrics.pkl')
print(f"Model: {metrics.get('best_clf', 'RandomForest')}")
print(f"Accuracy: {metrics['lda']:.1f}%  "
      f"(CV: {metrics['cv_mean']:.1f}% ± {metrics['cv_std']:.1f}%)")

# ── MediaPipe ─────────────────────────────────────────────────────
mp_face   = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True,
                              min_detection_confidence=0.5,
                              min_tracking_confidence=0.5)

# ── Same landmark indices as training ────────────────────────────
LEFT_EYE   = [33, 160, 158, 133, 153, 144]
RIGHT_EYE  = [362, 385, 387, 263, 373, 380]
LEFT_BROW  = [70, 63, 105, 66, 107]
RIGHT_BROW = [336, 296, 334, 293, 300]
KEY_LM     = [33,133,159,145,362,263,386,374,
              70,107,336,300,1,2,98,327,
              61,291,13,14,17,10,152,234,454,50,280]
NOSE_TIP   = 1
CHIN       = 152
LEFT_CHEEK = 234
RIGHT_CHEEK= 454
FOREHEAD   = 10

def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def pt(lm, idx, w, h):
    return (lm[idx].x * w, lm[idx].y * h)

def extract_features_rt(lm, w, h):
    """Real-time feature extraction — must match training exactly."""
    def ear(indices):
        p = [pt(lm, i, w, h) for i in indices]
        A = dist(p[1], p[5]); B = dist(p[2], p[4]); C = dist(p[0], p[3])
        return (A + B) / (2.0 * C + 1e-6)

    def mar():
        top  = pt(lm, 13, w, h); bottom = pt(lm, 14, w, h)
        left = pt(lm, 61, w, h); right  = pt(lm, 291, w, h)
        top2 = pt(lm, 82, w, h); bot2   = pt(lm, 87,  w, h)
        vert = (dist(top, bottom) + dist(top2, bot2)) / 2
        return vert / (dist(left, right) + 1e-6)

    def brow_h(brow_idx, eye_idx):
        brow_y = np.mean([lm[i].y*h for i in brow_idx])
        eye_y  = np.mean([lm[i].y*h for i in eye_idx])
        face_h = dist(pt(lm, FOREHEAD, w, h), pt(lm, CHIN, w, h))
        return (eye_y - brow_y) / (face_h + 1e-6)

    face_w = dist(pt(lm, LEFT_CHEEK, w, h), pt(lm, RIGHT_CHEEK, w, h))
    face_h = dist(pt(lm, FOREHEAD,   w, h), pt(lm, CHIN, w, h))
    cx     = lm[NOSE_TIP].x * w
    cy     = lm[NOSE_TIP].y * h

    le_ear = ear(LEFT_EYE);  re_ear = ear(RIGHT_EYE)
    lb_h   = brow_h(LEFT_BROW, LEFT_EYE)
    rb_h   = brow_h(RIGHT_BROW, RIGHT_EYE)

    # Furrow
    li = pt(lm, 107, w, h); ri = pt(lm, 336, w, h)
    furrow = dist(li, ri) / (face_w + 1e-6)

    # Head tilt
    le_c = np.mean([np.array(pt(lm,i,w,h)) for i in LEFT_EYE], axis=0)
    re_c = np.mean([np.array(pt(lm,i,w,h)) for i in RIGHT_EYE], axis=0)
    tilt = float(np.arctan2((re_c-le_c)[1], (re_c-le_c)[0]))

    # Smile
    lc = pt(lm, 61, w, h); rc = pt(lm, 291, w, h)
    top_lip = pt(lm, 0, w, h)
    smile = top_lip[1] - (lc[1]+rc[1])/2

    # Lip compression
    top = pt(lm,13,w,h); bot = pt(lm,14,w,h)
    left= pt(lm,61,w,h); right=pt(lm,291,w,h)
    lip_comp = dist(top,bot)/(dist(left,right)+1e-6)

    # FACS AUs
    inner_brow_y = (pt(lm,107,w,h)[1] + pt(lm,336,w,h)[1])/2
    au1 = (inner_brow_y - pt(lm,FOREHEAD,w,h)[1]) / (face_h+1e-6)
    au4 = dist(pt(lm,107,w,h), pt(lm,336,w,h)) / (face_w+1e-6)
    au6 = dist(pt(lm,145,w,h), pt(lm,50,w,h))  / (face_h+1e-6)
    lc2 = pt(lm,61,w,h); rc2=pt(lm,291,w,h)
    au12= (pt(lm,NOSE_TIP,w,h)[1] - (lc2[1]+rc2[1])/2) / (face_h+1e-6)
    avg_ear = (le_ear+re_ear)/2
    au43 = 1.0 - min(avg_ear*10, 1.0)

    base = [avg_ear, abs(le_ear-re_ear), mar(), lip_comp,
            (lb_h+rb_h)/2, abs(lb_h-rb_h), furrow, tilt, smile,
            le_ear, re_ear, lb_h, rb_h,
            au1, au4, au6, au12, au43]

    norm_lm = []
    for idx in KEY_LM:
        norm_lm.extend([(lm[idx].x*w - cx)/(face_w+1e-6),
                        (lm[idx].y*h - cy)/(face_h+1e-6)])

    return np.array(base + norm_lm, dtype=np.float32)

# ── Session + engine ──────────────────────────────────────────────
session = StudentSession()
engine  = EdTechAdaptationEngine(session)

pred_buffer  = deque(maxlen=15)
conf_history = deque(maxlen=80)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("\n🎓 EdTech Adaptive Learning System")
print("   Q=Quit  S=Summary  B=Break  +/-=Pace\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w  = frame.shape[:2]
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res   = face_mesh.process(rgb)

    pred  = 2
    proba = np.array([0.1, 0.1, 0.8])

    if res.multi_face_landmarks:
        lm = res.multi_face_landmarks[0].landmark
        try:
            feats      = extract_features_rt(lm, w, h).reshape(1, -1)
            vt = joblib.load('models/variance.pkl')   # load once at top (important)

            feats_vt   = vt.transform(feats)
            feats_sc   = scaler.transform(feats_vt)
            feats_sel  = selector.transform(feats_sc)
            feats_lda  = lda_model.transform(feats_sel)
            pred       = int(classifier.predict(feats_lda)[0])
            proba      = classifier.predict_proba(feats_lda)[0]
        except Exception as e:
            print(f"  Prediction error: {e}")

    pred_buffer.append(pred)
    smoothed = max(set(pred_buffer), key=list(pred_buffer).count)
    conf_history.append(float(proba[smoothed]))

    instructions = engine.evaluate(smoothed)
    frame = draw_hud(frame, smoothed, proba,
                     instructions, session, list(conf_history))

    cv2.imshow('EdTech Adaptive Learning — LDA', frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('s'):
        print(f"\n── Summary ──")
        print(f"  Time:      {session.session_minutes():.1f} min")
        print(f"  Pace:      {session.pace_name()}")
        print(f"  Hints:     {session.hints_shown}")
        print(f"  Slowdowns: {session.slowdowns}")
        for e in session.event_log:
            print(f"    {e}")
    elif key in (ord('+'), ord('=')):
        session.change_pace(+1, "manual")
    elif key == ord('-'):
        session.change_pace(-1, "manual")
    elif key == ord('b'):
        engine.push_message("⏸ Break time!", color=(0,200,255), duration=8.0)

cap.release()
cv2.destroyAllWindows()
print(f"\n🏁 Done — {session.session_minutes():.1f}min, "
      f"pace={session.pace_name()}, hints={session.hints_shown}")