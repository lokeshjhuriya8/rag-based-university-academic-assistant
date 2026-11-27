"""Offline checks for document-management and quiz validation helpers."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rag


class FakeCollection:
    def __init__(self, records: list[dict[str, object]]):
        self.records = records

    def get(self, where=None, include=None):
        records = self.records
        if where:
            key, value = next(iter(where.items()))
            records = [record for record in records if record["metadata"].get(key) == value]
        result = {"ids": [record["id"] for record in records]}
        if include and "metadatas" in include:
            result["metadatas"] = [record["metadata"] for record in records]
        if include and "documents" in include:
            result["documents"] = [record["document"] for record in records]
        return result

    def delete(self, ids):
        self.records[:] = [record for record in self.records if record["id"] not in ids]


class RagFeatureTests(unittest.TestCase):
    def test_safe_document_path_rejects_path_traversal(self) -> None:
        with self.assertRaises(ValueError):
            rag.safe_document_path("..\\outside.pdf")
        with self.assertRaises(ValueError):
            rag.safe_document_path("not-a-pdf.txt")

    def test_delete_document_removes_only_selected_source(self) -> None:
        records = [
            {"id": "one", "metadata": {"source": "delete-me.pdf"}, "document": "first"},
            {"id": "two", "metadata": {"source": "keep-me.pdf"}, "document": "second"},
        ]
        target = FakeCollection(records)
        # Use the project work directory because Windows sandbox temp folders
        # may prohibit atomic Path.replace(), which manifests intentionally use.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent / "work") as temporary:
            root = Path(temporary)
            docs = root / "documents"
            docs.mkdir()
            (docs / "delete-me.pdf").write_bytes(b"to remove")
            (docs / "keep-me.pdf").write_bytes(b"to retain")
            storage = root / "storage"
            storage.mkdir()
            (storage / "index_manifest.json").write_text(json.dumps({"delete-me.pdf": "old", "keep-me.pdf": "keep"}))
            with patch.object(rag, "DOCUMENTS_DIR", docs), patch.object(rag, "ROOT", root), patch.object(rag, "_managed_collections", return_value=[target]):
                result = rag.delete_document("delete-me.pdf")
            self.assertEqual(result["removed_chunks"], 1)
            self.assertFalse((docs / "delete-me.pdf").exists())
            self.assertTrue((docs / "keep-me.pdf").exists())
            self.assertEqual([record["metadata"]["source"] for record in records], ["keep-me.pdf"])

    def test_generate_quiz_validates_source_and_page(self) -> None:
        records = [
            {"id": "one", "metadata": {"source": "attendance.pdf", "page": 2, "chunk": 0}, "document": "Students must meet the attendance rule."},
        ]
        response = json.dumps([
            {
                "question": "What must students meet?",
                "options": {"A": "Attendance rule", "B": "Parking rule", "C": "Dress rule", "D": "Library rule"},
                "correct_answer": "A",
                "explanation": "The passage states that students must meet the attendance rule.",
                "source": "attendance.pdf",
                "page": 2,
            },
        ] * 5)
        with patch.object(rag, "collection", return_value=FakeCollection(records)), patch.object(rag, "_quiz_text", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "enough valid"):
                rag.generate_quiz(["attendance.pdf"], 5, "Easy")

    def test_generate_mixed_quiz_validates_each_question_type(self) -> None:
        records = [
            {"id": "one", "metadata": {"source": "attendance.pdf", "page": 2, "chunk": 0}, "document": "Students must meet the attendance rule."},
        ]
        response = json.dumps([
            {"question_type": "multiple_choice", "question": "What must students meet?", "options": {"A": "Attendance rule", "B": "Parking rule", "C": "Dress rule", "D": "Library rule"}, "correct_answer": "A", "explanation": "The passage states the attendance rule.", "source": "attendance.pdf", "page": 2},
            {"question_type": "true_false", "question": "Students must meet the attendance rule.", "correct_answer": "True", "explanation": "The passage says so.", "source": "attendance.pdf", "page": 2},
            {"question_type": "fill_blank", "question": "Students must meet the _____ rule.", "correct_answer": "attendance", "accepted_answers": ["Attendance", "the attendance"], "explanation": "The passage names attendance.", "source": "attendance.pdf", "page": 2},
            {"question_type": "short_answer", "question": "What rule must students meet?", "correct_answer": "The attendance rule.", "explanation": "This is stated in the passage.", "source": "attendance.pdf", "page": 2},
            {"question_type": "multiple_choice", "question": "Which rule is stated in the passage?", "options": {"A": "Attendance", "B": "Parking", "C": "Dress", "D": "Library"}, "correct_answer": "A", "explanation": "The passage mentions attendance.", "source": "attendance.pdf", "page": 2},
        ])
        with patch.object(rag, "collection", return_value=FakeCollection(records)), patch.object(rag, "_quiz_text", return_value=response):
            quiz = rag.generate_quiz(["attendance.pdf"], 5, "Easy", list(rag.QUIZ_TYPES), short_answer_marks=3)
        self.assertEqual({item["question_type"] for item in quiz}, set(rag.QUIZ_TYPES))
        self.assertEqual(next(item for item in quiz if item["question_type"] == "short_answer")["max_marks"], 3)

    def test_generate_each_question_format_individually(self) -> None:
        records = [{"id": "one", "metadata": {"source": "course.pdf", "page": 1, "chunk": 0}, "document": "Attendance is required."}]

        def entries_for(question_type: str) -> list[dict[str, object]]:
            entries = []
            for index in range(5):
                entry: dict[str, object] = {"question_type": question_type, "question": f"Question {index} about attendance", "correct_answer": "attendance", "explanation": "The passage states attendance is required.", "source": "course.pdf", "page": 1}
                if question_type == "multiple_choice":
                    entry.update({"options": {"A": "Attendance", "B": "Parking", "C": "Library", "D": "Transport"}, "correct_answer": "A"})
                elif question_type == "true_false":
                    entry.update({"question": f"Attendance is required statement {index}.", "correct_answer": "True"})
                elif question_type == "fill_blank":
                    entry.update({"question": f"Attendance is _____ for students {index}.", "correct_answer": "required", "accepted_answers": ["required", "mandatory"]})
                else:
                    entry.update({"question": f"What is required for students {index}?", "correct_answer": "Attendance is required."})
                entries.append(entry)
            return entries

        for question_type in rag.QUIZ_TYPES:
            with self.subTest(question_type=question_type), patch.object(rag, "collection", return_value=FakeCollection(records)), patch.object(rag, "_quiz_text", return_value=json.dumps(entries_for(question_type))):
                quiz = rag.generate_quiz(["course.pdf"], 5, "Easy", [question_type], short_answer_marks=2)
            self.assertEqual({item["question_type"] for item in quiz}, {question_type})

    def test_evaluation_handles_objective_short_answers_and_deadlines(self) -> None:
        quiz = [
            {"question_type": "multiple_choice", "question": "MCQ", "options": {"A": "Correct", "B": "Wrong", "C": "Wrong", "D": "Wrong"}, "correct_answer": "A", "explanation": "Explanation", "source": "course.pdf", "page": 1, "max_marks": 1},
            {"question_type": "true_false", "question": "Statement", "correct_answer": "True", "explanation": "Explanation", "source": "course.pdf", "page": 1, "max_marks": 1},
            {"question_type": "fill_blank", "question": "The _____ rule.", "correct_answer": "attendance", "accepted_answers": ["attendance", "the attendance"], "explanation": "Explanation", "source": "course.pdf", "page": 1, "max_marks": 1},
            {"question_type": "short_answer", "question": "Explain rule", "correct_answer": "Attendance is required.", "explanation": "Explanation", "source": "course.pdf", "page": 1, "max_marks": 3},
        ]
        answers = {0: "A", 1: "true", 2: " The Attendance ", 3: "Attendance is required."}
        with patch.object(rag, "_quiz_text", return_value=json.dumps([{"index": 3, "marks": 3, "feedback": "Accurate and complete."}])):
            short_grades = rag.grade_short_answers(quiz, answers)
        results = rag.evaluate_quiz(quiz, answers, short_grades)
        self.assertEqual(results["correct"], 4)
        self.assertEqual(results["marks_obtained"], 6)
        self.assertEqual(results["unanswered"], 0)
        self.assertEqual(rag.quiz_remaining_seconds(110.2, now=100), 11)
        self.assertEqual(rag.quiz_remaining_seconds(100, now=101), 0)


if __name__ == "__main__":
    unittest.main()
