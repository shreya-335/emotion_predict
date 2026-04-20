"""
EdTech Feature Extraction — v2
Focus: HIGH-QUALITY facial action features, not raw landmarks
Classes: Engaged(0), Confused(1), Bored(2)
"""

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import os
from pathlib import Path

mp_face_mesh = mp.solutions.face_mesh
face_mesh    = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.3
)

# ── Landmark indices ──────────────────────────────────────────────
LEFT_EYE      = [33, 160, 158, 133, 153, 144]
RIGHT_EYE     = [362, 385, 387, 263, 373, 380]
LEFT_BROW     = [70, 63, 105, 66, 107]
RIGHT_BROW    = [336, 296, 334, 293, 300]
MOUTH_OUTER   = [61, 291, 13, 14, 17, 0]
MOUTH_INNER   = [78, 308, 82, 312, 87, 317]
NOSE_TIP      = 1
CHIN          = 152
LEFT_CHEEK    = 234
RIGHT_CHEEK   = 454
FOREHEAD      = 10

# ── Feature extraction ────────────────────────────────────────────
def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def pt(lm, idx, w, h):
    return (lm[idx].x * w, lm[idx].y * h)

def eye_aspect_ratio(lm, indices, w, h):
    p = [pt(lm, i, w, h) for i in indices]
    A = dist(p[1], p[5])
    B = dist(p[2], p[4])
    C = dist(p[0], p[3])
    return (A + B) / (2.0 * C + 1e-6)

def mouth_aspect_ratio(lm, w, h):
    # Multiple vertical / horizontal pairs for robustness
    top    = pt(lm, 13,  w, h)
    bottom = pt(lm, 14,  w, h)
    left   = pt(lm, 61,  w, h)
    right  = pt(lm, 291, w, h)
    top2   = pt(lm, 82,  w, h)
    bot2   = pt(lm, 87,  w, h)
    vert   = (dist(top, bottom) + dist(top2, bot2)) / 2
    horiz  = dist(left, right)
    return vert / (horiz + 1e-6)

def brow_height(lm, brow_idx, eye_idx, w, h):
    """Normalized brow height relative to eye and face size."""
    brow_y = np.mean([lm[i].y * h for i in brow_idx])
    eye_y  = np.mean([lm[i].y * h for i in eye_idx])
    face_h = dist(pt(lm, FOREHEAD, w, h), pt(lm, CHIN, w, h))
    return (eye_y - brow_y) / (face_h + 1e-6)

def brow_furrow(lm, w, h):
    """Distance between inner brow corners — small = furrowed (confused)."""
    left_inner  = pt(lm, 107, w, h)
    right_inner = pt(lm, 336, w, h)
    face_w = dist(pt(lm, LEFT_CHEEK, w, h), pt(lm, RIGHT_CHEEK, w, h))
    return dist(left_inner, right_inner) / (face_w + 1e-6)

def head_tilt(lm, w, h):
    """Roll angle from eye line — head tilt = confusion signal."""
    le_center = np.mean([np.array(pt(lm, i, w, h)) for i in LEFT_EYE], axis=0)
    re_center = np.mean([np.array(pt(lm, i, w, h)) for i in RIGHT_EYE], axis=0)
    delta = re_center - le_center
    return np.arctan2(delta[1], delta[0])   # radians

def smile_score(lm, w, h):
    """
    Mouth corner lift — positive = smile (engaged),
    negative = downturn (bored/confused).
    """
    left_corner  = pt(lm, 61,  w, h)
    right_corner = pt(lm, 291, w, h)
    top_lip      = pt(lm, 0,   w, h)
    avg_corner_y = (left_corner[1] + right_corner[1]) / 2
    return (top_lip[1] - avg_corner_y)   # positive = corners below = frown

def eye_openness_ratio(lm, w, h):
    """Average EAR normalized — low = drowsy/bored."""
    le = eye_aspect_ratio(lm, LEFT_EYE,  w, h)
    re = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
    return (le + re) / 2, abs(le - re)   # avg + asymmetry

def lip_compression(lm, w, h):
    """Tight lips = concentration/confusion."""
    top    = pt(lm, 13,  w, h)
    bottom = pt(lm, 14,  w, h)
    left   = pt(lm, 61,  w, h)
    right  = pt(lm, 291, w, h)
    vert   = dist(top, bottom)
    horiz  = dist(left, right)
    return vert / (horiz + 1e-6)   # low = compressed lips

def face_action_units(lm, w, h):
    """
    Inspired by FACS action units:
    AU1  - Inner brow raise
    AU2  - Outer brow raise
    AU4  - Brow lowerer (furrow)
    AU6  - Cheek raiser (real smile)
    AU12 - Lip corner puller (smile)
    AU43 - Eyes closed
    """
    face_h = dist(pt(lm, FOREHEAD, w, h), pt(lm, CHIN, w, h))
    face_w = dist(pt(lm, LEFT_CHEEK, w, h), pt(lm, RIGHT_CHEEK, w, h))

    # AU1: inner brow raise (forehead crease indicator)
    l_inner = pt(lm, 107, w, h)
    r_inner = pt(lm, 336, w, h)
    inner_brow_y = (l_inner[1] + r_inner[1]) / 2
    forehead_y   = pt(lm, FOREHEAD, w, h)[1]
    au1 = (inner_brow_y - forehead_y) / (face_h + 1e-6)

    # AU4: brow furrow (normalized inner brow distance)
    au4 = dist(l_inner, r_inner) / (face_w + 1e-6)

    # AU6: cheek raise (cheek-to-eye distance)
    l_eye_bottom = pt(lm, 145, w, h)
    l_cheek      = pt(lm, 50,  w, h)
    au6 = dist(l_eye_bottom, l_cheek) / (face_h + 1e-6)

    # AU12: lip corner pull
    lc = pt(lm, 61,  w, h)
    rc = pt(lm, 291, w, h)
    nose_y = pt(lm, NOSE_TIP, w, h)[1]
    au12 = (nose_y - (lc[1] + rc[1])/2) / (face_h + 1e-6)

    # AU43: eye closure
    le, _ = eye_openness_ratio(lm, w, h)
    au43  = 1.0 - min(le * 10, 1.0)   # 0=open, 1=closed

    return au1, au4, au6, au12, au43

def extract_features(img_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return None

    h, w = img.shape[:2]
    # Upscale small FER images for better landmark detection
    if w < 96:
        scale = 96 / w
        img   = cv2.resize(img, (96, int(h * scale)))
        h, w  = img.shape[:2]

    rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)
    if not result.multi_face_landmarks:
        return None

    lm = result.multi_face_landmarks[0].landmark

    # ── Core ratio features ───────────────────────────────────────
    le_ear  = eye_aspect_ratio(lm, LEFT_EYE,  w, h)
    re_ear  = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
    avg_ear = (le_ear + re_ear) / 2
    ear_asym= abs(le_ear - re_ear)

    mar     = mouth_aspect_ratio(lm, w, h)
    lip_comp= lip_compression(lm, w, h)

    lb_h    = brow_height(lm, LEFT_BROW,  LEFT_EYE,  w, h)
    rb_h    = brow_height(lm, RIGHT_BROW, RIGHT_EYE, w, h)
    avg_brow= (lb_h + rb_h) / 2
    brow_asym= abs(lb_h - rb_h)

    furrow  = brow_furrow(lm, w, h)
    tilt    = head_tilt(lm, w, h)
    smile   = smile_score(lm, w, h)

    # ── FACS action units ─────────────────────────────────────────
    au1, au4, au6, au12, au43 = face_action_units(lm, w, h)

    # ── Normalized key landmark positions (face-relative) ─────────
    # Use only the most discriminative landmarks (not all 468)
    KEY_LM = [
        # Eyes
        33, 133, 159, 145,       # L eye corners + top/bottom
        362, 263, 386, 374,      # R eye corners + top/bottom
        # Brows
        70, 107, 336, 300,
        # Nose
        1, 2, 98, 327,
        # Mouth
        61, 291, 13, 14, 17,
        # Face outline
        10, 152, 234, 454,
        # Cheeks
        50, 280,
    ]

    face_w = dist(pt(lm, LEFT_CHEEK, w, h), pt(lm, RIGHT_CHEEK, w, h))
    face_h = dist(pt(lm, FOREHEAD,   w, h), pt(lm, CHIN, w, h))
    cx     = lm[NOSE_TIP].x * w
    cy     = lm[NOSE_TIP].y * h

    norm_lm = []
    for idx in KEY_LM:
        nx = (lm[idx].x * w - cx) / (face_w + 1e-6)
        ny = (lm[idx].y * h - cy) / (face_h + 1e-6)
        norm_lm.extend([nx, ny])

    # ── Combine all features ──────────────────────────────────────
    features = [
        # Primary action features (most important for EdTech)
        avg_ear,      # eye openness — bored = low
        ear_asym,     # eye asymmetry — confused = high
        mar,          # mouth openness — engaged = sometimes high
        lip_comp,     # lip compression — confused = low
        avg_brow,     # brow height — confused = raised
        brow_asym,    # brow asymmetry — confused = high
        furrow,       # brow furrow — confused = low
        tilt,         # head tilt — confused = higher
        smile,        # smile score — engaged = negative
        le_ear,       # left EAR
        re_ear,       # right EAR
        lb_h,         # left brow height
        rb_h,         # right brow height
        au1,          # inner brow raise
        au4,          # brow furrow (FACS)
        au6,          # cheek raise
        au12,         # lip corner pull
        au43,         # eye closure
    ] + norm_lm      # 27 key landmarks × 2 = 54 values

    return features

# ── Label maps ────────────────────────────────────────────────────
FER_MAP = {
    'happy':    0,   # Engaged
    'surprise': 0,   # Engaged
    'fear':     1,   # Confused
    'angry':    1,   # Confused
    'neutral':  2,   # Bored
    'sad':      2,   # Bored
}

CK_MAP = {
    'happy':    0,
    'surprise': 0,
    'fear':     1,
    'anger':    1,
    'contempt': 1,
    'sadness':  2,
}

LABEL_NAMES = {0: 'Engaged', 1: 'Confused', 2: 'Bored'}

def load_dataset(base_path, label_map, dataset_name):
    data, labels = [], []
    base = Path(base_path)
    if not base.exists():
        return data, labels

    for emotion_dir in sorted(base.rglob('*')):
        if not emotion_dir.is_dir():
            continue
        emotion = emotion_dir.name.lower()
        if emotion not in label_map:
            continue
        label  = label_map[emotion]
        images = (list(emotion_dir.glob('*.jpg')) +
                  list(emotion_dir.glob('*.png')) +
                  list(emotion_dir.glob('*.jpeg')))
        count = 0
        for img_file in images:
            feats = extract_features(img_file)
            if feats:
                data.append(feats)
                labels.append(label)
                count += 1
        if count:
            print(f"  [{dataset_name}] {emotion:<12} "
                  f"→ class {label} ({LABEL_NAMES[label]:<10}): {count}")
    return data, labels

if __name__ == '__main__':
    all_X, all_y = [], []

    print("\n── Loading FER2013 ──────────────────────────────────────")
    for split in ['train', 'test']:
        X, y = load_dataset(f'data/raw/fer2013/{split}', FER_MAP, f'FER2013/{split}')
        all_X.extend(X); all_y.extend(y)
    print(f"  FER2013 total: {len(all_X)} samples")

    print("\n── Loading CK+ ──────────────────────────────────────────")
    ck_paths = ['data/raw/ckplus', 'data/raw/ckplus/CK+48',
                'data/raw/ckplus/ck+48', 'data/raw/ckplus/CK48']
    ck_start = len(all_X)
    for path in ck_paths:
        if Path(path).exists():
            X, y = load_dataset(path, CK_MAP, 'CK+')
            all_X.extend(X); all_y.extend(y)
            if len(all_X) > ck_start:
                break
    print(f"  CK+ total: {len(all_X) - ck_start} samples")

    print(f"\n── Combined: {len(all_X)} total samples ──────────")
    for cls in sorted(set(all_y)):
        print(f"  Class {cls} ({LABEL_NAMES[cls]:<10}): {all_y.count(cls)} samples")

    # ── Feature names ─────────────────────────────────────────────
    KEY_LM = [33,133,159,145,362,263,386,374,
              70,107,336,300,1,2,98,327,
              61,291,13,14,17,10,152,234,454,50,280]
    base_cols = [
        'avg_ear','ear_asym','mar','lip_comp',
        'avg_brow','brow_asym','furrow','head_tilt','smile',
        'left_ear','right_ear','left_brow','right_brow',
        'au1','au4','au6','au12','au43'
    ]
    lm_cols = [f'lm{idx}_{ax}' for idx in KEY_LM for ax in ['x','y']]
    all_cols = base_cols + lm_cols

    df = pd.DataFrame(all_X, columns=all_cols)
    df['label'] = all_y

    os.makedirs('data/processed', exist_ok=True)
    df.to_csv('data/processed/features.csv', index=False)
    print(f"\nSaved → data/processed/features.csv  {df.shape}")
    print(f"Features per sample: {len(all_cols)} "
          f"(18 action features + {len(lm_cols)} normalized landmarks)")