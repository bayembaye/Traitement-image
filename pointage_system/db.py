import sqlite3
import pickle
from datetime import date, datetime

DB_PATH = 'attendance.db'


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            face_encoding BLOB,
            registered_at TEXT DEFAULT CURRENT_TIMESTAMP
        )''')
        c.execute('''CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            FOREIGN KEY(person_id) REFERENCES persons(id),
            UNIQUE(person_id, date)
        )''')
        conn.commit()


def add_person(name: str, face_encoding) -> int:
    enc_blob = pickle.dumps(face_encoding)
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute('INSERT OR REPLACE INTO persons (name, face_encoding) VALUES (?, ?)',
                  (name, enc_blob))
        conn.commit()
        return c.lastrowid


def get_all_persons():
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute('SELECT id, name, face_encoding, registered_at FROM persons ORDER BY name')
        rows = c.fetchall()
    result = []
    for pid, name, enc_blob, reg_at in rows:
        encoding = pickle.loads(enc_blob) if enc_blob else None
        result.append({'id': pid, 'name': name, 'encoding': encoding, 'registered_at': reg_at})
    return result


def mark_attendance(person_id: int) -> bool:
    today = date.today().isoformat()
    now = datetime.now().strftime('%H:%M:%S')
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute('INSERT OR IGNORE INTO attendance (person_id, date, time) VALUES (?, ?, ?)',
                  (person_id, today, now))
        conn.commit()
        return c.rowcount > 0


def get_today_attendance():
    today = date.today().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute('''SELECT p.name, a.time
                     FROM attendance a JOIN persons p ON a.person_id = p.id
                     WHERE a.date = ? ORDER BY a.time''', (today,))
        return [{'name': r[0], 'time': r[1]} for r in c.fetchall()]


def get_today_marked_names():
    today = date.today().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute('''SELECT p.name FROM attendance a
                     JOIN persons p ON a.person_id = p.id
                     WHERE a.date = ?''', (today,))
        return {r[0] for r in c.fetchall()}


def get_all_attendance():
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute('''SELECT p.name, a.date, a.time
                     FROM attendance a JOIN persons p ON a.person_id = p.id
                     ORDER BY a.date DESC, a.time DESC''')
        return [{'name': r[0], 'date': r[1], 'time': r[2]} for r in c.fetchall()]


def delete_person(person_id: int):
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute('DELETE FROM attendance WHERE person_id = ?', (person_id,))
        c.execute('DELETE FROM persons WHERE id = ?', (person_id,))
        conn.commit()
