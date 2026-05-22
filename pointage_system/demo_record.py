"""
Script d'enregistrement de démo autonome (sans Flask).
Lance la caméra, applique toutes les détections et enregistre
le résultat dans demo_output.mp4 (max 5 minutes).

Usage:
    python demo_record.py
    python demo_record.py --duration 120   # 2 minutes
"""
import argparse
import time
import cv2
import numpy as np
import face_recognition
import mediapipe as mp
from datetime import datetime
import os, sys

# ── Paramètres ───────────────────────────────────────────────────────
DEFAULT_DURATION  = 300   # secondes (5 min max)
OUTPUT_FILE       = 'demo_output.mp4'
FACE_EVERY        = 5     # reconnaissance toutes les N trames
RAISE_THRESHOLD   = 0.12

# ── Optionnel : charger les visages depuis la DB si elle existe ───────
def load_known_faces():
    if not os.path.exists('attendance.db'):
        return []
    try:
        import db
        persons = db.get_all_persons()
        return [(p['id'], p['name'], p['encoding'])
                for p in persons if p['encoding'] is not None]
    except Exception:
        return []


def is_hand_raised(landmarks, PL):
    if not landmarks:
        return False
    lm = landmarks.landmark
    try:
        lw = lm[PL.LEFT_WRIST].y;  ls = lm[PL.LEFT_SHOULDER].y
        rw = lm[PL.RIGHT_WRIST].y; rs = lm[PL.RIGHT_SHOULDER].y
        return (ls - lw) > RAISE_THRESHOLD or (rs - rw) > RAISE_THRESHOLD
    except Exception:
        return False


def draw_hud(frame, count, hand_raised, elapsed, total, faces, marked):
    h, w = frame.shape[:2]
    out  = frame.copy()

    # ── Barre de progression ──────────────────────────────────────────
    prog = int(w * elapsed / total)
    cv2.rectangle(out, (0, h - 6), (prog, h), (0, 212, 255), -1)

    # ── Timer ─────────────────────────────────────────────────────────
    rem  = int(total - elapsed)
    ts   = f"REC {elapsed:.0f}s / {total:.0f}s  |  reste {rem}s"
    cv2.putText(out, ts, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # ── Compteur personnes ────────────────────────────────────────────
    cv2.rectangle(out, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.addWeighted(out, 0.55, frame, 0.45, 0, out)
    cv2.putText(out, f"Personnes detectees : {count}", (12, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 212, 255), 2)

    # ── Main levée ────────────────────────────────────────────────────
    if hand_raised:
        cv2.putText(out, "!  MAIN LEVEE  !", (w - 310, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)

    # ── Boîtes visages ────────────────────────────────────────────────
    for (top, right, bottom, left, name, _) in faces:
        already = name in marked
        color = (30, 200, 30) if already else \
                ((0, 165, 255) if (hand_raised and name != 'Inconnu') else \
                 (255, 165, 0 if name != 'Inconnu' else 0))
        cv2.rectangle(out, (left, top), (right, bottom), color, 2)
        cv2.rectangle(out, (left, bottom - 38), (right, bottom), color, cv2.FILLED)
        status = 'PRESENT' if already else \
                 ('Pointage...' if hand_raised and name != 'Inconnu' else
                  ('Lever la main' if name != 'Inconnu' else 'Non enregistre'))
        cv2.putText(out, name,   (left + 5, bottom - 22),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(out, status, (left + 5, bottom - 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.44, (255, 255, 255), 1)

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--duration', type=int, default=DEFAULT_DURATION)
    args = parser.parse_args()

    known = load_known_faces()
    print(f"[INFO] {len(known)} visage(s) chargé(s) depuis la base de données")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(OUTPUT_FILE, fourcc, fps_in, (640, 480))

    _mp    = mp.solutions.pose
    pose   = _mp.Pose(static_image_mode=False, model_complexity=1,
                      min_detection_confidence=0.5, min_tracking_confidence=0.5)
    draw   = mp.solutions.drawing_utils

    face_cache   = []
    frame_count  = 0
    marked       = set()
    start        = time.time()

    print(f"[INFO] Enregistrement démarré → {OUTPUT_FILE}  (durée max {args.duration}s)")
    print("[INFO] Appuyez sur 'q' pour arrêter plus tôt")

    while True:
        elapsed = time.time() - start
        if elapsed >= args.duration:
            break

        ok, frame = cap.read()
        if not ok:
            continue

        frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Pose
        pose_res   = pose.process(rgb)
        hand_up    = is_hand_raised(pose_res.pose_landmarks, _mp.PoseLandmark)

        # Skeleton
        if pose_res.pose_landmarks:
            draw.draw_landmarks(
                frame, pose_res.pose_landmarks, _mp.POSE_CONNECTIONS,
                draw.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                draw.DrawingSpec(color=(245,  66,230), thickness=2, circle_radius=2),
            )

        # Face recognition
        if frame_count % FACE_EVERY == 0 and known:
            small  = cv2.resize(rgb, (0, 0), fx=0.5, fy=0.5)
            locs   = face_recognition.face_locations(small, model='hog')
            encs   = face_recognition.face_encodings(small, locs)
            face_cache = []
            for (t, r, b, l), enc in zip(locs, encs):
                name, pid = 'Inconnu', None
                dists = face_recognition.face_distance([kp[2] for kp in known], enc)
                best  = int(np.argmin(dists)) if len(dists) else -1
                if best >= 0 and dists[best] < 0.50:
                    pid, name = known[best][0], known[best][1]
                face_cache.append((t*2, r*2, b*2, l*2, name, pid))
                if hand_up and name != 'Inconnu':
                    marked.add(name)
        elif frame_count % FACE_EVERY == 0:
            # No known faces — still detect count
            small     = cv2.resize(rgb, (0, 0), fx=0.5, fy=0.5)
            locs      = face_recognition.face_locations(small, model='hog')
            face_cache = [(t*2, r*2, b*2, l*2, 'Inconnu', None) for (t,r,b,l) in locs]

        out = draw_hud(frame, len(face_cache), hand_up,
                       elapsed, args.duration, face_cache, marked)
        writer.write(out)

        cv2.imshow('Demo Pointage — appuyer Q pour arreter', out)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    pose.close()

    dur = time.time() - start
    print(f"\n[OK] Vidéo enregistrée : {OUTPUT_FILE}  ({dur:.1f}s)")


if __name__ == '__main__':
    main()
