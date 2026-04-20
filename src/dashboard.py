import cv2
import numpy as np
import time

STATE_LABELS = {0: 'Engaged 😊', 1: 'Confused 😕', 2: 'Bored 😴'}
STATE_COLORS = {0: (50,200,100), 1: (50,140,255), 2: (180,180,60)}
PACE_COLORS  = {1:(100,200,255), 2:(80,180,255),
                3:(200,200,50),  4:(100,220,100), 5:(50,200,100)}

EDTECH_ACTIONS = {
    0: "Engaging content — keep going!",
    1: "Showing hint & slowing down...",
    2: "Speeding up content pace...",
}

def draw_hud(frame, pred, proba, instructions, session, conf_history):
    h, w = frame.shape[:2]

    # ── Dark top bar ──────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 115), (15, 15, 25), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # ── Student state ─────────────────────────────────────────────
    state_col = STATE_COLORS[pred]
    cv2.putText(frame, STATE_LABELS[pred],
                (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.05, state_col, 2)

    # ── Confidence bar ────────────────────────────────────────────
    conf    = proba[pred]
    bar_end = int(conf * 210)
    cv2.rectangle(frame, (12, 50), (222, 66), (50,50,50), -1)
    cv2.rectangle(frame, (12, 50), (12+bar_end, 66), state_col, -1)
    cv2.putText(frame, f"Confidence: {conf*100:.0f}%",
                (228, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180,180,180), 1)

    # ── Session timer ─────────────────────────────────────────────
    mins = int(session.session_minutes())
    secs = int((session.session_minutes() % 1) * 60)
    cv2.putText(frame, f"Session: {mins:02d}:{secs:02d}",
                (12, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140,140,140), 1)

    # ── Pace badge (top right) ────────────────────────────────────
    pace     = instructions['pace']
    pace_col = PACE_COLORS[pace]
    bx       = w - 200
    cv2.rectangle(frame, (bx, 8), (w-10, 58), pace_col, -1)
    cv2.putText(frame, "CONTENT PACE",  (bx+8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20,20,20), 1)
    cv2.putText(frame, instructions['pace_name'], (bx+8, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20,20,20), 2)

    # ── Stats (top right, below badge) ───────────────────────────
    cv2.putText(frame, f"Hints: {session.hints_shown}  Slowdowns: {session.slowdowns}",
                (bx, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160,160,160), 1)

    # ── Probability bars for all 3 states ────────────────────────
    bar_info = [(0,'Engaged',(50,200,100)),
                (1,'Confused',(50,140,255)),
                (2,'Bored',(180,180,60))]
    for i, (cls, name, col) in enumerate(bar_info):
        by = 130 + i*45
        fill = int(proba[cls] * 150)
        cv2.rectangle(frame, (w-165, by), (w-165+150, by+18), (50,50,50), -1)
        if fill > 0:
            cv2.rectangle(frame, (w-165, by), (w-165+fill, by+18), col, -1)
        cv2.putText(frame, f"{name} {proba[cls]*100:.0f}%",
                    (w-165, by-4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190,190,190), 1)

    # ── Confusion meter (bottom bar) ──────────────────────────────
    conf_r = instructions['conf_ratio']
    eng_r  = instructions['eng_ratio']
    bar_y  = h - 35

    # Background
    cv2.rectangle(frame, (10, bar_y), (w-10, bar_y+22), (40,40,40), -1)
    # Confusion fill (red side)
    conf_fill = int(conf_r * (w-20))
    col_c = (50,140,255) if conf_r > 0.5 else (200,200,50) if conf_r > 0.25 else (50,200,100)
    if conf_fill > 0:
        cv2.rectangle(frame, (10, bar_y), (10+conf_fill, bar_y+22), col_c, -1)
    cv2.putText(frame, f"Confusion: {conf_r*100:.0f}%   Engagement: {eng_r*100:.0f}%",
                (16, bar_y+16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255,255,255), 1)

    # ── EdTech action label ───────────────────────────────────────
    action_label = EDTECH_ACTIONS.get(pred, "")
    cv2.putText(frame, action_label,
                (12, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140,200,255), 1)

    # ── Adaptation message ────────────────────────────────────────
    msg = instructions.get('action_text')
    if msg:
        txt = msg['text']
        col = msg['color']
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        tx = max(10, (w-tw)//2)
        # Background pill
        cv2.rectangle(frame, (tx-8, h-80), (tx+tw+8, h-58), (20,20,30), -1)
        cv2.putText(frame, txt, (tx, h-62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

    # ── Confidence sparkline ──────────────────────────────────────
    if len(conf_history) > 2:
        sx, sy, sw, sh = 12, 130, 160, 50
        pts = []
        for i, v in enumerate(conf_history):
            px = sx + int(i / len(conf_history) * sw)
            py = sy + sh - int(v * sh)
            pts.append((px, py))
        for i in range(len(pts)-1):
            cv2.line(frame, pts[i], pts[i+1], (100,200,255), 1)
        cv2.putText(frame, "Confidence", (sx, sy-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100,200,255), 1)

    return frame