import os
import sqlite3
import tempfile
import unittest

from database import EventDB


class DatabaseTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "t.db")
        self.db = EventDB(self.path)

    def tearDown(self):
        self.db.close()
        self.dir.cleanup()

    def enroll(self, name="A", faces=3):
        did = self.db.add_driver(name)
        self.db.add_face_samples(did, [b"png-bytes"] * faces)
        self.db.save_eye_profile(did, {"left": [0, 0, 1, 1], "right": [0, 0, 1, 1]}, "dark", 0.02, 0.03, 0.01, 2.5)
        return did

    def test_enroll_and_read_back(self):
        did = self.enroll("딱코먼")
        blobs, labels = self.db.load_face_samples()
        self.assertEqual((len(blobs), set(labels)), (3, {did}))
        profile = self.db.get_eye_profile(did)
        self.assertEqual((profile["feature"], profile["threshold"]), ("dark", 0.02))
        self.assertEqual(self.db.find_driver("딱코먼"), did)
        self.assertEqual(self.db.list_drivers()[0][1:2], ("딱코먼",))

    def test_re_enroll_replaces_old_data(self):
        did = self.enroll("A", faces=5)
        again = self.db.add_driver("A")
        self.assertEqual(again, did)
        self.assertEqual(self.db.load_face_samples(), ([], []))
        self.assertIsNone(self.db.get_eye_profile(did))

    def test_summary_counts_only_drowsy_events(self):
        did = self.enroll()
        sid = self.db.start_session(did)
        self.db.log_event(sid, "DROWSY", 2.0, "WARNING")
        self.db.log_event(sid, "AUTO_PULL_OVER", 4.0, "PULL_OVER")
        self.db.log_event(sid, "VEHICLE_STOPPED", 0.0)
        self.db.end_session(sid)
        row = self.db.session_summary()[0]
        self.assertEqual((row[3], row[5]), (1, "A"))
        self.assertEqual(self.db.vehicle_summary(), (1, 0))
        total, warnings, pull_overs, longest = self.db.alert_summary()
        self.assertEqual((total, warnings), (1, 1))

    def test_invalid_alert_level_is_rejected(self):
        sid = self.db.start_session()
        with self.assertRaises(ValueError):
            self.db.log_event(sid, "DROWSY", 1.0, "LOUD")

    def test_rename(self):
        self.enroll("A"); self.enroll("B")
        self.assertTrue(self.db.rename_driver("A", "C"))
        self.assertIsNone(self.db.find_driver("A"))
        self.assertFalse(self.db.rename_driver("없는사람", "D"))
        with self.assertRaises(ValueError):
            self.db.rename_driver("C", "B")

    def test_delete_keeps_history_as_guest(self):
        did = self.enroll("A")
        sid = self.db.start_session(did)
        self.db.log_event(sid, "DROWSY", 2.0, "WARNING")
        self.db.delete_driver(did)
        self.assertIsNone(self.db.find_driver("A"))
        self.assertEqual(self.db.load_face_samples(), ([], []))
        self.assertIsNone(self.db.get_eye_profile(did))
        self.assertEqual(self.db.session_summary()[0][5], "Guest")      # 기록은 익명으로 남음

    def test_delete_with_history_removes_everything(self):
        did = self.enroll("A")
        sid = self.db.start_session(did)
        self.db.log_event(sid, "DROWSY", 2.0, "WARNING")
        self.db.delete_driver(did, delete_history=True)
        self.assertEqual(self.db.session_summary(), [])
        self.assertEqual(self.db.recent_events(), [])

    def test_old_database_is_migrated(self):
        old = os.path.join(self.dir.name, "old.db")
        c = sqlite3.connect(old)
        c.execute("CREATE TABLE sessions(id INTEGER PRIMARY KEY AUTOINCREMENT, start_time TEXT, end_time TEXT)")
        c.execute("CREATE TABLE events(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, time TEXT, event_type TEXT, closed_sec REAL)")
        c.execute("INSERT INTO sessions(start_time) VALUES('2026-01-01T00:00:00')")
        c.execute("INSERT INTO events(session_id, time, event_type, closed_sec) VALUES(1,'t','WARNING',1.5)")
        c.commit(); c.close()
        db = EventDB(old)
        self.assertEqual(db.session_summary()[0][5], "Guest")
        self.assertEqual(db.recent_events(include_alert_level=True)[0][4], "WARNING")   # 예전 기록의 단계 복원
        db.close()


if __name__ == "__main__":
    unittest.main()
