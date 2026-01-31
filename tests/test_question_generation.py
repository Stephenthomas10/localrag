"""Tests for question generation module."""

import json
import tempfile
from pathlib import Path
import pytest


class TestQuestionGeneration:
    """Tests for question generator."""

    @pytest.fixture
    def sample_chunks(self):
        """Create sample chunk lookup data."""
        return {
            "doc1.pdf_0001": {
                "chunk_id": "doc1.pdf_0001",
                "source_pdf": "doc1.pdf",
                "page_span": [1],
                "section_path": ["Introduction"],
                "chunk_type": "heading",
                "text": "## Introduction\nThis document describes the main concepts. "
                        "Machine learning is defined as the study of algorithms.",
                "char_len": 120,
            },
            "doc1.pdf_0002": {
                "chunk_id": "doc1.pdf_0002",
                "source_pdf": "doc1.pdf",
                "page_span": [1, 2],
                "section_path": ["Introduction", "Background"],
                "chunk_type": "paragraph",
                "text": "The revenue for 2024 was Rs. 15,000 crores. "
                        "Net profit margin improved to 12.5% compared to previous year.",
                "char_len": 100,
            },
            "2401.12345v1.pdf_0001": {
                "chunk_id": "2401.12345v1.pdf_0001",
                "source_pdf": "2401.12345v1.pdf",
                "page_span": [1],
                "section_path": ["Abstract"],
                "chunk_type": "heading",
                "text": "## Abstract\nWe propose a novel method for text classification. "
                        "Our model achieves 95% accuracy on the benchmark dataset.",
                "char_len": 130,
            },
            "annual-report-2024.pdf_0001": {
                "chunk_id": "annual-report-2024.pdf_0001",
                "source_pdf": "annual-report-2024.pdf",
                "page_span": [5],
                "section_path": ["Financial Highlights"],
                "chunk_type": "table",
                "text": "| Metric | 2024 | 2023 |\n|--------|------|------|\n"
                        "| Revenue | 5000 | 4500 |\n| Profit | 800 | 700 |",
                "char_len": 100,
            },
        }

    def test_load_chunk_lookup(self, sample_chunks, tmp_path):
        """Test loading chunk lookup JSON."""
        from src.eval.question_generator import load_chunk_lookup

        chunk_file = tmp_path / "chunks.json"
        with open(chunk_file, 'w') as f:
            json.dump(sample_chunks, f)

        loaded = load_chunk_lookup(chunk_file)
        assert len(loaded) == 4
        assert "doc1.pdf_0001" in loaded

    def test_group_chunks_by_pdf(self, sample_chunks):
        """Test grouping chunks by PDF."""
        from src.eval.question_generator import group_chunks_by_pdf

        grouped = group_chunks_by_pdf(sample_chunks)

        assert len(grouped) == 3
        assert "doc1.pdf" in grouped
        assert len(grouped["doc1.pdf"]) == 2

    def test_is_arxiv_pdf(self):
        """Test arXiv PDF detection."""
        from src.eval.question_generator import is_arxiv_pdf

        assert is_arxiv_pdf("2401.12345v1.pdf") is True
        assert is_arxiv_pdf("2024.01234.pdf") is True
        assert is_arxiv_pdf("annual-report.pdf") is False
        assert is_arxiv_pdf("document.pdf") is False

    def test_is_annual_report(self):
        """Test annual report detection."""
        from src.eval.question_generator import is_annual_report

        assert is_annual_report("annual-report-2024.pdf") is True
        assert is_annual_report("Company-AR-2024.pdf") is True
        assert is_annual_report("2401.12345v1.pdf") is False

    def test_generate_questions_creates_file(self, sample_chunks, tmp_path):
        """Test that generate_questions creates output file."""
        from src.eval.question_generator import generate_questions, GeneratorConfig

        chunk_file = tmp_path / "chunks.json"
        out_file = tmp_path / "questions.jsonl"

        with open(chunk_file, 'w') as f:
            json.dump(sample_chunks, f)

        config = GeneratorConfig(
            seed=42,
            arxiv_count=5,
            annual_report_count=5,
            unanswerable_count=3,
        )

        result = generate_questions(chunk_file, out_file, config)

        assert out_file.exists()
        assert len(result.questions) > 0

    def test_generated_questions_valid_jsonl(self, sample_chunks, tmp_path):
        """Test that output is valid JSONL."""
        from src.eval.question_generator import generate_questions, GeneratorConfig

        chunk_file = tmp_path / "chunks.json"
        out_file = tmp_path / "questions.jsonl"

        with open(chunk_file, 'w') as f:
            json.dump(sample_chunks, f)

        config = GeneratorConfig(
            seed=42,
            arxiv_count=3,
            annual_report_count=3,
            unanswerable_count=2,
        )

        generate_questions(chunk_file, out_file, config)

        # Verify each line is valid JSON
        with open(out_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    data = json.loads(line)
                    assert "qid" in data
                    assert "question" in data
                    assert "answerable" in data

    def test_unanswerable_questions_have_no_evidence(self, sample_chunks, tmp_path):
        """Test that unanswerable questions have empty evidence."""
        from src.eval.question_generator import generate_questions, GeneratorConfig

        chunk_file = tmp_path / "chunks.json"
        out_file = tmp_path / "questions.jsonl"

        with open(chunk_file, 'w') as f:
            json.dump(sample_chunks, f)

        config = GeneratorConfig(
            seed=42,
            arxiv_count=2,
            annual_report_count=2,
            unanswerable_count=5,
        )

        result = generate_questions(chunk_file, out_file, config)

        unanswerable = [q for q in result.questions if not q.answerable]
        assert len(unanswerable) >= 1

        for q in unanswerable:
            assert q.answerable is False
            assert len(q.evidence) == 0
            assert q.category == "unanswerable"

    def test_answerable_questions_have_answer(self, sample_chunks, tmp_path):
        """Test that answerable questions have answers."""
        from src.eval.question_generator import generate_questions, GeneratorConfig

        chunk_file = tmp_path / "chunks.json"
        out_file = tmp_path / "questions.jsonl"

        with open(chunk_file, 'w') as f:
            json.dump(sample_chunks, f)

        config = GeneratorConfig(
            seed=42,
            arxiv_count=3,
            annual_report_count=3,
            unanswerable_count=1,
        )

        result = generate_questions(chunk_file, out_file, config)

        answerable = [q for q in result.questions if q.answerable]

        for q in answerable:
            assert q.answer, f"Question {q.qid} should have an answer"

    def test_deterministic_with_seed(self, sample_chunks, tmp_path):
        """Test that same seed produces same questions."""
        from src.eval.question_generator import generate_questions, GeneratorConfig

        chunk_file = tmp_path / "chunks.json"
        with open(chunk_file, 'w') as f:
            json.dump(sample_chunks, f)

        config = GeneratorConfig(seed=12345, arxiv_count=3, annual_report_count=3, unanswerable_count=2)

        out1 = tmp_path / "q1.jsonl"
        out2 = tmp_path / "q2.jsonl"

        result1 = generate_questions(chunk_file, out1, config)
        result2 = generate_questions(chunk_file, out2, config)

        assert len(result1.questions) == len(result2.questions)

        for q1, q2 in zip(result1.questions, result2.questions):
            assert q1.question == q2.question
