"""
Video processor: face recognition + MediaPipe pose (raised-hand detection).
Runs in a background thread; Flask routes pull the latest JPEG frames.
"""
import cv2
import numpy as np
import face_recognition
import mediapipe as mp
import threading
import time
from datetime import datetime
import db


class VideoProcessor:
    FACE_SCALE = 0.5        # downscale factor for faster face detection
    FACE_EVERY = 5          # run face recognition every N frames
    RAISE_THRESHOLD = 0.12  # how far wrist must be above shoulder (normalized)

    def __init__(self):
        self._lock = threading.Lock()
        self.running = False

        # Frames (JPEG bytes)
        self._attendance_jpeg = None
        self._counter_jpeg = None
        self._raw_jpeg = None

        # Shared state
        self.room_count = 0
        self.known_persons = []   # list of (id, name, encoding)
        self.marked_today = set() # names already marked today

        # Face detection cache
        self._face_cache = []     # [(top,right,bottom,left, name, pid), ...]
        self._frame_count = 0

        # MediaPipe pose (single-person, real-time)
        _mp = mp.solutions.pose
        self._mp_pose = _mp
        self._pose = _mp.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._draw = mp.solutions.drawing_utils
        self._draw_styles = mp.solutions.drawing_styles

        self.reload_persons()
        self.marked_today = db.get_today_marked_names()

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def reload_persons(self):
        persons = db.get_all_persons()
        self.known_persons = [
            (p['id'], p['name'], p['encoding'])
            for p in persons if p['encoding'] is not None
        ]

    def start(self):
        self.running = True
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def stop(self):
        self.running = False

    def get_attendance_jpeg(self):
        with self._lock:
            return self._attendance_jpeg

    def get_counter_jpeg(self):
        with self._lock:
            return self._counter_jpeg

    def get_raw_jpeg(self):
        with self._lock:
            return self._raw_jpeg

    # ------------------------------------------------------------------ #
    #  Background thread                                                   #
    # ------------------------------------------------------------------ #

    def _run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        while self.running:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            self._frame_count += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # --- Pose (fast, every frame) ---
            pose_res = self._pose.process(rgb)
            hand_raised = self._is_hand_raised(pose_res.pose_landmarks)

            # --- Face recognition (throttled) ---
            if self._frame_count % self.FACE_EVERY == 0:
                small = cv2.resize(rgb, (0, 0), fx=self.FACE_SCALE, fy=self.FACE_SCALE)
                self._face_cache = self._recognize(small)

            self.room_count = len(self._face_cache)

            att_frame = self._build_attendance_frame(frame, pose_res, hand_raised)
            cnt_frame = self._build_counter_frame(frame)

            att_jpeg = self._encode_jpeg(att_frame)
            cnt_jpeg = self._encode_jpeg(cnt_frame)
            raw_jpeg = self._encode_jpeg(frame)

            with self._lock:
                self._attendance_jpeg = att_jpeg
                self._counter_jpeg = cnt_jpeg
                self._raw_jpeg = raw_jpeg

        cap.release()

    # ------------------------------------------------------------------ #
    #  Hand-raise detection                                                #
    # ------------------------------------------------------------------ #

    def _is_hand_raised(self, landmarks) -> bool:
        if not landmarks:
            return False
        lm = landmarks.landmark
        PL = self._mp_pose.PoseLandmark
        try:
            lw_y = lm[PL.LEFT_WRIST].y
            rw_y = lm[PL.RIGHT_WRIST].y
            ls_y = lm[PL.LEFT_SHOULDER].y
            rs_y = lm[PL.RIGHT_SHOULDER].y
            # smaller y = higher in image → wrist above shoulder
            return (ls_y - lw_y) > self.RAISE_THRESHOLD or \
                   (rs_y - rw_y) > self.RAISE_THRESHOLD
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    #  Face recognition                                                    #
    # ------------------------------------------------------------------ #

    def _recognize(self, rgb_small):
        scale = int(1 / self.FACE_SCALE)
        locs = face_recognition.face_locations(rgb_small, model='hog')
        if not locs:
            return []
        encs = face_recognition.face_encodings(rgb_small, locs)
        results = []
        for (t, r, b, l), enc in zip(locs, encs):
            name, pid = 'Inconnu', None
            if self.known_persons:
                known = [kp[2] for kp in self.known_persons]
                dists = face_recognition.face_distance(known, enc)
                best = int(np.argmin(dists))
                if dists[best] < 0.50:
                    pid = self.known_persons[best][0]
                    name = self.known_persons[best][1]
            results.append((t * scale, r * scale, b * scale, l * scale, name, pid))
        return results

    # ------------------------------------------------------------------ #
    #  Frame builders                                                      #
    # ------------------------------------------------------------------ #

    def _build_attendance_frame(self, frame, pose_res, hand_raised: bool):
        out = frame.copy()

        # Pose skeleton
        if pose_res.pose_landmarks:
            self._draw.draw_landmarks(
                out,
                pose_res.pose_landmarks,
                self._mp_pose.POSE_CONNECTIONS,
                self._draw.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=3),
                self._draw.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
            )

        # "Hand raised" banner
        if hand_raised:
            overlay = out.copy()
            cv2.rectangle(overlay, (0, 0), (out.shape[1], 70), (0, 220, 220), -1)
            cv2.addWeighted(overlay, 0.35, out, 0.65, 0, out)
            cv2.putText(out, '  MAIN LEVEE !  ', (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)

        # Face boxes
        for (top, right, bottom, left, name, pid) in self._face_cache:
            already = name in self.marked_today

            if already:
                color, status = (30, 200, 30), 'PRESENT'
            elif name == 'Inconnu':
                color, status = (0, 0, 220), 'Non enregistre'
            elif hand_raised:
                color, status = (0, 165, 255), 'Pointage en cours...'
                if pid and name not in self.marked_today:
                    if db.mark_attendance(pid):
                        self.marked_today.add(name)
            else:
                color, status = (255, 165, 0), 'Levez la main pour pointer'

            cv2.rectangle(out, (left, top), (right, bottom), color, 2)
            cv2.rectangle(out, (left, bottom - 42), (right, bottom), color, cv2.FILLED)
            cv2.putText(out, name,   (left + 6, bottom - 24),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1)
            cv2.putText(out, status, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1)

        # Clock
        ts = datetime.now().strftime('%d/%m/%Y  %H:%M:%S')
        cv2.putText(out, ts, (10, out.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        return out

    def _build_counter_frame(self, frame):
        out = frame.copy()
        h, w = out.shape[:2]

        # Draw face boxes
        for (top, right, bottom, left, name, _) in self._face_cache:
            cv2.rectangle(out, (left, top), (right, bottom), (0, 255, 150), 2)

        # Top banner
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)

        count = self.room_count
        label = f'Personnes dans la salle :  {count}'
        cv2.putText(out, label, (20, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 100), 3)

        # Bottom timestamp
        ts = datetime.now().strftime('%H:%M:%S')
        cv2.putText(out, ts, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)
        return out

    @staticmethod
    def _encode_jpeg(frame):
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes()
