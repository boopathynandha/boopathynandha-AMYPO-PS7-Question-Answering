import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import rag, sql_assistant


class CitationTests(unittest.TestCase):
    def test_valid_citation_is_extracted(self):
        self.assertEqual(rag.split_citations("The fee is 45000 [S1].", 1), ("The fee is 45000.", [1]))

    def test_missing_or_out_of_range_citation_is_not_accepted(self):
        self.assertEqual(rag.split_citations("Unsupported answer", 1), ("Unsupported answer", []))
        self.assertEqual(rag.split_citations("Unsupported answer [S9]", 1), ("Unsupported answer", []))

    @patch("app.rag.store.search", return_value=[{"record_id": "x#chunk0", "source": "x", "text": "Some text", "similarity": 0.9}])
    @patch("app.rag.llm.generate", return_value="An answer without a source")
    def test_uncited_model_answer_is_refused(self, _generate, _search):
        result = rag.answer("Question?")
        self.assertFalse(result["answered"])
        self.assertEqual(result["sources"], [])


class SQLiteSafetyTests(unittest.TestCase):
    def test_database_is_opened_read_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.db"
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE students (id INTEGER, name TEXT)")
            connection.execute("INSERT INTO students VALUES (1, 'Asha')")
            connection.commit()
            connection.close()
            self.assertIn("students", sql_assistant.schema_for(path))
            connection = sql_assistant._connect(path)
            try:
                with self.assertRaises(sqlite3.DatabaseError):
                    connection.execute("DELETE FROM students")
            finally:
                connection.close()

    @patch("app.sql_assistant.llm.generate", return_value="SELECT name FROM students")
    def test_generated_select_returns_rows(self, _generate):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.db"
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE students (id INTEGER, name TEXT)")
            connection.execute("INSERT INTO students VALUES (1, 'Asha')")
            connection.commit()
            connection.close()
            result = sql_assistant.ask_database(path, "Show student names")
            self.assertEqual(result["columns"], ["name"])
            self.assertEqual(result["rows"], [["Asha"]])


if __name__ == "__main__":
    unittest.main()
