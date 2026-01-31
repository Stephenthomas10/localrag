"""Question and evidence schema for evaluation."""

import json
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
from loguru import logger


class Evidence(BaseModel):
    """Evidence reference for a question."""
    pdf: str
    page: Optional[int] = None
    span: Optional[str] = None  # Expected text span in the document
    chunk_id: Optional[str] = None  # Reference to chunk_lookup entry


class Question(BaseModel):
    """Evaluation question with metadata."""
    qid: str
    pdf_set: list[str] = []  # List of PDFs this question applies to
    question: str
    answer: str = ""  # Gold answer (may be empty if unanswerable)
    answerable: bool = True
    evidence: list[Evidence] = []
    category: str = "general"  # factual, table, reasoning, etc.
    difficulty: str = "medium"  # easy, medium, hard


class QuestionSet(BaseModel):
    """Collection of questions for evaluation."""
    questions: list[Question] = []
    metadata: dict = {}

    @property
    def total(self) -> int:
        return len(self.questions)

    @property
    def answerable_count(self) -> int:
        return sum(1 for q in self.questions if q.answerable)

    def filter_by_pdf(self, pdf_name: str) -> list[Question]:
        """Get questions for a specific PDF."""
        return [q for q in self.questions if pdf_name in q.pdf_set]

    def filter_by_category(self, category: str) -> list[Question]:
        """Get questions of a specific category."""
        return [q for q in self.questions if q.category == category]


def load_questions(path: Path) -> QuestionSet:
    """
    Load questions from JSONL file.

    Expected format (one per line):
    {"qid": "...", "pdf_set": [...], "question": "...", "answer": "...", ...}
    """
    path = Path(path)

    if not path.exists():
        logger.warning(f"Questions file not found: {path}")
        return QuestionSet()

    questions = []

    with open(path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)

                # Handle single PDF field
                if 'pdf' in data and 'pdf_set' not in data:
                    data['pdf_set'] = [data.pop('pdf')]

                # Parse evidence
                if 'evidence' in data:
                    data['evidence'] = [
                        Evidence(**e) if isinstance(e, dict) else e
                        for e in data['evidence']
                    ]

                questions.append(Question(**data))

            except Exception as e:
                logger.warning(f"Failed to parse question on line {line_num}: {e}")

    logger.info(f"Loaded {len(questions)} questions from {path}")
    return QuestionSet(questions=questions)


def save_questions(questions: QuestionSet, path: Path):
    """Save questions to JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w', encoding='utf-8') as f:
        for q in questions.questions:
            f.write(q.model_dump_json() + '\n')

    logger.debug(f"Saved {len(questions.questions)} questions to {path}")


def create_sample_questions() -> QuestionSet:
    """Create sample questions for testing."""
    return QuestionSet(
        questions=[
            Question(
                qid="sample_001",
                pdf_set=["sample.pdf"],
                question="What is the main topic of this document?",
                answer="",
                answerable=True,
                category="general",
            ),
            Question(
                qid="sample_002",
                pdf_set=["sample.pdf"],
                question="What are the key findings mentioned in the introduction?",
                answer="",
                answerable=True,
                category="factual",
            ),
            Question(
                qid="sample_003",
                pdf_set=["sample.pdf"],
                question="What is the total value in Table 1?",
                answer="",
                answerable=True,
                category="table",
            ),
        ],
        metadata={"type": "sample"}
    )


def validate_question(q: Question) -> list[str]:
    """Validate a single question and return list of issues."""
    issues = []

    if not q.qid:
        issues.append("Missing qid")

    if not q.question:
        issues.append("Missing question text")

    if not q.pdf_set:
        issues.append("Missing pdf_set")

    if q.answerable and not q.answer and not q.evidence:
        issues.append("Answerable question should have answer or evidence")

    return issues
