"""SQLite 데이터베이스: 졸음 기록 저장"""
import json
import sqlite3
from datetime import datetime

from config import DB_PATH


def now():
    return datetime.now().isoformat(timespec="seconds")


class EventDB:
    ALERT_LEVELS = ("WARNING", "PULL_OVER")

    def __init__(self, path=DB_PATH):
        self.conn = sqlite3.connect(path)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS sessions(
            id INTEGER PRIMARY KEY AUTOINCREMENT, start_time TEXT, end_time TEXT)""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS drivers(
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE, created_at TEXT)""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS face_samples(
            id INTEGER PRIMARY KEY AUTOINCREMENT, driver_id INTEGER, image BLOB,
            FOREIGN KEY(driver_id) REFERENCES drivers(id))""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS eye_profiles(
            driver_id INTEGER PRIMARY KEY, layout TEXT, feature TEXT, threshold REAL,
            open_mean REAL, closed_mean REAL, quality REAL, created_at TEXT,
            FOREIGN KEY(driver_id) REFERENCES drivers(id))""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS ear_profiles(
            driver_id INTEGER PRIMARY KEY, threshold REAL, open_mean REAL, closed_mean REAL,
            quality REAL, created_at TEXT, FOREIGN KEY(driver_id) REFERENCES drivers(id))""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER,
            time TEXT, event_type TEXT, closed_sec REAL,
            alert_level TEXT CHECK(
                alert_level IS NULL OR alert_level IN ('WARNING', 'PULL_OVER')
            ),
            FOREIGN KEY(session_id) REFERENCES sessions(id))""")
        session_cols = {row[1] for row in self.conn.execute("PRAGMA table_info(sessions)")}
        if "driver_id" not in session_cols:
            self.conn.execute("ALTER TABLE sessions ADD COLUMN driver_id INTEGER")
        columns = {row[1] for row in self.conn.execute("PRAGMA table_info(events)")}
        if "alert_level" not in columns:
            self.conn.execute("ALTER TABLE events ADD COLUMN alert_level TEXT")
        self.conn.execute(
            """UPDATE events
               SET alert_level = event_type
               WHERE alert_level IS NULL AND event_type IN (?, ?)""",
            self.ALERT_LEVELS,
        )
        self.conn.commit()

    def start_session(self, driver_id=None):
        cur = self.conn.execute("INSERT INTO sessions(start_time, driver_id) VALUES(?,?)",
                                (now(), driver_id))
        self.conn.commit()
        return cur.lastrowid

    def end_session(self, session_id):
        self.conn.execute("UPDATE sessions SET end_time=? WHERE id=?", (now(), session_id))
        self.conn.commit()

    def log_event(self, session_id, event_type, closed_sec, alert_level=None):
        if alert_level is not None and alert_level not in self.ALERT_LEVELS:
            raise ValueError(
                f"alert_level must be one of {self.ALERT_LEVELS}, got {alert_level!r}"
            )
        self.conn.execute(
            """INSERT INTO events(
                session_id, time, event_type, closed_sec, alert_level
            ) VALUES(?,?,?,?,?)""",
            (session_id, now(), event_type, round(closed_sec, 2), alert_level))
        self.conn.commit()

    def session_summary(self):
        """세션별 졸음 횟수와 최대 지속 시간"""
        return self.conn.execute("""
            SELECT s.id, s.start_time, s.end_time, COUNT(CASE WHEN e.event_type = 'DROWSY' THEN 1 END),
                   COALESCE(MAX(e.closed_sec), 0),
                   COALESCE(d.name, 'Guest')
            FROM sessions s LEFT JOIN events e ON e.session_id = s.id
            LEFT JOIN drivers d ON d.id = s.driver_id
            GROUP BY s.id ORDER BY s.id DESC""").fetchall()

    def alert_summary(self):
        """Return total drowsy, warning, pull-over, and longest duration counts."""
        return self.conn.execute("""
            SELECT
                COUNT(*),
                COALESCE(SUM(CASE WHEN alert_level = 'WARNING' THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN alert_level = 'PULL_OVER' THEN 1 ELSE 0 END), 0),
                COALESCE(MAX(closed_sec), 0)
            FROM events
            WHERE event_type = 'DROWSY'
        """).fetchone()

    def vehicle_summary(self):
        """(자동 정차 횟수, 운전자 직접 개입 횟수)"""
        return self.conn.execute("""
            SELECT COALESCE(SUM(event_type = 'AUTO_PULL_OVER'), 0),
                   COALESCE(SUM(event_type = 'DRIVER_TAKEOVER'), 0) FROM events""").fetchone()

    def recent_events(self, limit=10, include_alert_level=False):
        columns = "session_id, time, event_type, closed_sec"
        if include_alert_level:
            columns += ", alert_level"
        return self.conn.execute(
            f"SELECT {columns} FROM events ORDER BY id DESC LIMIT ?",
            (limit,)).fetchall()

    # ---------- 운전자 등록 (enroll) ----------
    def add_driver(self, name):
        """새 운전자 등록. 같은 이름이 있으면 기존 얼굴/눈 데이터를 지우고 다시 등록한다."""
        row = self.conn.execute("SELECT id FROM drivers WHERE name=?", (name,)).fetchone()
        if row:
            driver_id = row[0]
            self.conn.execute("DELETE FROM face_samples WHERE driver_id=?", (driver_id,))
            self.conn.execute("DELETE FROM eye_profiles WHERE driver_id=?", (driver_id,))
            self.conn.execute("DELETE FROM ear_profiles WHERE driver_id=?", (driver_id,))
        else:
            driver_id = self.conn.execute("INSERT INTO drivers(name, created_at) VALUES(?,?)",
                                          (name, now())).lastrowid
        self.conn.commit()
        return driver_id

    def add_face_samples(self, driver_id, png_blobs):
        self.conn.executemany("INSERT INTO face_samples(driver_id, image) VALUES(?,?)",
                              [(driver_id, b) for b in png_blobs])
        self.conn.commit()

    def save_eye_profile(self, driver_id, layout, feature, threshold, open_mean, closed_mean, quality):
        self.conn.execute(
            """INSERT OR REPLACE INTO eye_profiles(driver_id, layout, feature, threshold,
               open_mean, closed_mean, quality, created_at) VALUES(?,?,?,?,?,?,?,?)""",
            (driver_id, json.dumps(layout), feature, threshold, open_mean, closed_mean, quality, now()))
        self.conn.commit()

    def get_eye_profile(self, driver_id):
        row = self.conn.execute(
            "SELECT layout, feature, threshold, quality FROM eye_profiles WHERE driver_id=?",
            (driver_id,)).fetchone()
        if row is None:
            return None
        return {"layout": json.loads(row[0]), "feature": row[1], "threshold": row[2], "quality": row[3]}

    def save_ear_profile(self, driver_id, threshold, open_mean, closed_mean, quality):
        self.conn.execute(
            """INSERT OR REPLACE INTO ear_profiles(driver_id, threshold, open_mean, closed_mean, quality, created_at)
               VALUES(?,?,?,?,?,?)""", (driver_id, threshold, open_mean, closed_mean, quality, now()))
        self.conn.commit()

    def get_ear_profile(self, driver_id):
        row = self.conn.execute(
            "SELECT threshold, open_mean, closed_mean, quality FROM ear_profiles WHERE driver_id=?",
            (driver_id,)).fetchone()
        if row is None:
            return None
        return {"threshold": row[0], "open_mean": row[1], "closed_mean": row[2], "quality": row[3]}

    def get_driver_name(self, driver_id):
        row = self.conn.execute("SELECT name FROM drivers WHERE id=?", (driver_id,)).fetchone()
        return row[0] if row else None

    def find_driver(self, name):
        row = self.conn.execute("SELECT id FROM drivers WHERE name=?", (name,)).fetchone()
        return row[0] if row else None

    def list_drivers(self):
        """(id, 이름, 등록일, 얼굴 샘플 수, 눈 보정 품질)"""
        return self.conn.execute("""
            SELECT d.id, d.name, d.created_at, COUNT(f.id), p.quality
            FROM drivers d LEFT JOIN face_samples f ON f.driver_id = d.id
            LEFT JOIN eye_profiles p ON p.driver_id = d.id
            GROUP BY d.id ORDER BY d.id""").fetchall()

    def driver_info(self, driver_id):
        row = self.conn.execute("""
            SELECT d.name, d.created_at, (SELECT COUNT(*) FROM face_samples WHERE driver_id = d.id),
                   p.feature, p.threshold, p.quality, (SELECT COUNT(*) FROM sessions WHERE driver_id = d.id)
            FROM drivers d LEFT JOIN eye_profiles p ON p.driver_id = d.id WHERE d.id = ?""", (driver_id,)).fetchone()
        if row is None:
            return None
        keys = ("name", "created_at", "face_samples", "feature", "threshold", "quality", "sessions")
        return dict(zip(keys, row))

    def rename_driver(self, old, new):
        """이름 변경. 반환: 성공 True / 옛 이름이 없으면 False. 새 이름이 이미 있으면 ValueError"""
        if self.find_driver(old) is None:
            return False
        if self.find_driver(new) is not None:
            raise ValueError(f"'{new}' 이름이 이미 있습니다.")
        self.conn.execute("UPDATE drivers SET name=? WHERE name=?", (new, old))
        self.conn.commit()
        return True

    def delete_driver(self, driver_id, delete_history=False):
        """운전자와 얼굴 사진, 눈 기준값을 삭제한다. 주행 기록은 기본적으로 익명(Guest)으로 남기고,
        delete_history=True 이면 그 운전자의 세션/졸음 기록도 함께 지운다."""
        if delete_history:
            self.conn.execute("DELETE FROM events WHERE session_id IN (SELECT id FROM sessions WHERE driver_id=?)", (driver_id,))
            self.conn.execute("DELETE FROM sessions WHERE driver_id=?", (driver_id,))
        else:
            self.conn.execute("UPDATE sessions SET driver_id=NULL WHERE driver_id=?", (driver_id,))
        self.conn.execute("DELETE FROM face_samples WHERE driver_id=?", (driver_id,))
        self.conn.execute("DELETE FROM eye_profiles WHERE driver_id=?", (driver_id,))
        self.conn.execute("DELETE FROM ear_profiles WHERE driver_id=?", (driver_id,))
        self.conn.execute("DELETE FROM drivers WHERE id=?", (driver_id,))
        self.conn.commit()
        self.conn.execute("VACUUM")   # 지운 얼굴 사진이 파일 안에 남지 않도록 정리

    def load_face_samples(self):
        """(이미지 BLOB 리스트, driver_id 리스트)"""
        rows = self.conn.execute("SELECT image, driver_id FROM face_samples").fetchall()
        return [r[0] for r in rows], [r[1] for r in rows]

    def close(self):
        self.conn.close()
