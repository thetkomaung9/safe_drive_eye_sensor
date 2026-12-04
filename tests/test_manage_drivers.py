import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import manage_drivers
from database import EventDB


class ManageDriversTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "t.db")
        db = EventDB(self.path)
        did = db.add_driver("딱코먼")
        db.add_face_samples(did, [b"x"] * 2)
        db.close()

    def tearDown(self):
        self.dir.cleanup()

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = manage_drivers.main(["--db", self.path, *args])
        return code, out.getvalue()

    def exists(self, name):
        db = EventDB(self.path); found = db.find_driver(name) is not None; db.close()
        return found

    def test_list_and_info(self):
        code, text = self.run_cli("list")
        self.assertEqual(code, 0); self.assertIn("딱코먼", text)
        code, text = self.run_cli("info", "딱코먼")
        self.assertEqual(code, 0); self.assertIn("얼굴 샘플: 2장", text)
        self.assertEqual(self.run_cli("info", "없음")[0], 1)

    def test_rename(self):
        self.assertEqual(self.run_cli("rename", "딱코먼", "Thet")[0], 0)
        self.assertTrue(self.exists("Thet")); self.assertFalse(self.exists("딱코먼"))

    def test_delete_asks_confirmation(self):
        with mock.patch("builtins.input", return_value="no"):
            self.assertEqual(self.run_cli("delete", "딱코먼")[0], 1)
        self.assertTrue(self.exists("딱코먼"))                       # 취소하면 남아 있음
        with mock.patch("builtins.input", return_value="yes"):
            self.assertEqual(self.run_cli("delete", "딱코먼")[0], 0)
        self.assertFalse(self.exists("딱코먼"))

    def test_delete_with_yes_flag(self):
        self.assertEqual(self.run_cli("delete", "딱코먼", "--yes")[0], 0)
        self.assertFalse(self.exists("딱코먼"))


if __name__ == "__main__":
    unittest.main()
