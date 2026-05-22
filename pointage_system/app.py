"""
Système de Pointage par Reconnaissance Faciale + Geste (main levée)
Run:  python app.py
Then open http://localhost:5000
"""
import os
import base64

import cv2
import numpy as np
import face_recognition
from flask import Flask, Response, jsonify, render_template, request

import db
from processor import VideoProcessor

app = Flask(__name__)

# Initialise DB and start camera processor
db.init_db()
processor = VideoProcessor()
processor.start()


# ────────────────────────────────────────────
#  MJPEG stream generator
# ────────────────────────────────────────────

def _stream(get_jpeg_func):
    blank_jpeg = None
    while True:
        jpeg = get_jpeg_func()
        if jpeg is None:
            if blank_jpeg is None:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, 'Camera non disponible', (80, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (80, 80, 80), 2)
                _, buf = cv2.imencode('.jpg', blank)
                blank_jpeg = buf.tobytes()
            jpeg = blank_jpeg
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')


# ────────────────────────────────────────────
#  Page routes
# ────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/counter')
def counter():
    return render_template('counter.html')


@app.route('/register')
def register():
    return render_template('register.html')


@app.route('/records')
def records():
    return render_template('records.html')


# ────────────────────────────────────────────
#  Video streams
# ────────────────────────────────────────────

@app.route('/video/attendance')
def video_attendance():
    return Response(
        _stream(processor.get_attendance_jpeg),
        mimetype='multipart/x-mixed-replace; boundary=frame',
    )


@app.route('/video/counter')
def video_counter():
    return Response(
        _stream(processor.get_counter_jpeg),
        mimetype='multipart/x-mixed-replace; boundary=frame',
    )


@app.route('/video/raw')
def video_raw():
    return Response(
        _stream(processor.get_raw_jpeg),
        mimetype='multipart/x-mixed-replace; boundary=frame',
    )


@app.route('/api/snapshot')
def api_snapshot():
    jpeg = processor.get_raw_jpeg()
    if jpeg is None:
        return jsonify({'success': False, 'error': 'Caméra non disponible'})
    b64 = base64.b64encode(jpeg).decode('ascii')
    return jsonify({'success': True, 'image': 'data:image/jpeg;base64,' + b64})


# ────────────────────────────────────────────
#  JSON API
# ────────────────────────────────────────────

@app.route('/api/attendance')
def api_attendance():
    return jsonify(db.get_today_attendance())


@app.route('/api/all_attendance')
def api_all_attendance():
    return jsonify(db.get_all_attendance())


@app.route('/api/room_count')
def api_room_count():
    return jsonify({'count': processor.room_count})


@app.route('/api/persons')
def api_persons():
    persons = db.get_all_persons()
    return jsonify([
        {'id': p['id'], 'name': p['name'], 'registered_at': p['registered_at']}
        for p in persons
    ])


@app.route('/api/register', methods=['POST'])
def api_register():
    data = request.get_json(silent=True) or {}
    name = (data.get('name') or '').strip()
    image_b64 = data.get('image', '')

    if not name:
        return jsonify({'success': False, 'error': 'Nom requis'})
    if not image_b64:
        return jsonify({'success': False, 'error': 'Image requise'})

    try:
        # Strip data-URL header if present
        if ',' in image_b64:
            image_b64 = image_b64.split(',', 1)[1]
        img_bytes = base64.b64decode(image_b64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return jsonify({'success': False, 'error': 'Image invalide'})

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb)
        if not locs:
            return jsonify({'success': False, 'error': 'Aucun visage détecté dans la photo'})

        encoding = face_recognition.face_encodings(rgb, locs)[0]
        db.add_person(name, encoding)
        processor.reload_persons()
        return jsonify({'success': True, 'message': f'{name} enregistré avec succès'})

    except Exception as exc:
        return jsonify({'success': False, 'error': str(exc)})


@app.route('/api/delete_person/<int:person_id>', methods=['DELETE'])
def api_delete_person(person_id):
    db.delete_person(person_id)
    processor.reload_persons()
    return jsonify({'success': True})


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
