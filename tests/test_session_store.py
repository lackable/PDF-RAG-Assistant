import importlib
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import config


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        root = Path(self.temp_directory.name)
        config.SESSIONS_DIR = root
        config.SESSIONS_DB_FILE = root / "sessions.db"
        sys.modules.pop("session_store", None)
        self.store = importlib.import_module("session_store")

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_session_lifecycle(self):
        created = self.store.create_session()
        self.store.append_message(
            created["id"], "query", "Question", "Answer", sources=[]
        )
        history = self.store.get_history(created["id"])
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["output"], "Answer")
        self.assertTrue(self.store.rename_session(created["id"], "Renamed"))
        self.assertEqual(self.store.get_session(created["id"])["name"], "Renamed")
        self.assertTrue(self.store.delete_session(created["id"]))
        self.assertIsNone(self.store.get_session(created["id"]))

    def test_concurrent_messages_are_not_lost(self):
        session_id = self.store.create_session()["id"]

        def append(index):
            self.store.append_message(
                session_id, "query", f"Q{index}", f"A{index}", sources=[]
            )

        with ThreadPoolExecutor(max_workers=5) as executor:
            list(executor.map(append, range(20)))
        self.assertEqual(len(self.store.get_history(session_id)), 20)

    def test_invalid_uuid_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.get_session("..\\docstore\\docstore")


if __name__ == "__main__":
    unittest.main()
