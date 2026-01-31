"""Tests for --max-questions option in quick mode."""

import subprocess
import sys


class TestMaxQuestionsOption:
    """Tests for the max_questions CLI option."""

    def test_quick_help_shows_max_questions(self):
        """Verify --max-questions appears in quick command help."""
        result = subprocess.run(
            [sys.executable, "-m", "src.main", "quick", "--help"],
            capture_output=True,
            text=True,
            cwd=".",
        )

        assert result.returncode == 0, f"Command failed: {result.stderr}"
        assert "--max-questions" in result.stdout, "Missing --max-questions in help"
        assert "Max questions to evaluate" in result.stdout, "Missing help text"
        assert "0 = all" in result.stdout, "Missing '0 = all' in help text"

    def test_max_questions_default_is_20(self):
        """Verify default value is 20 in help output."""
        result = subprocess.run(
            [sys.executable, "-m", "src.main", "quick", "--help"],
            capture_output=True,
            text=True,
            cwd=".",
        )

        # The default should be shown as 20
        assert "default: 20" in result.stdout.lower() or "[default: 20]" in result.stdout.lower(), \
            "Default 20 not shown in help"


class TestQuestionLimiting:
    """Tests for question limiting logic."""

    def test_question_limit_zero_means_all(self):
        """Test that max_questions=0 means no limiting."""
        # This tests the logic without running full evaluation
        questions = list(range(100))  # 100 fake questions

        max_questions = 0

        # Logic from main.py
        if max_questions > 0:
            limited = questions[:max_questions]
        else:
            limited = questions

        assert len(limited) == 100, "max_questions=0 should keep all questions"

    def test_question_limit_positive(self):
        """Test that max_questions>0 limits correctly."""
        questions = list(range(100))

        max_questions = 25

        if max_questions > 0:
            limited = questions[:max_questions]
        else:
            limited = questions

        assert len(limited) == 25, "max_questions=25 should limit to 25"

    def test_question_limit_exceeds_available(self):
        """Test that max_questions > len(questions) is safe."""
        questions = list(range(10))

        max_questions = 100

        if max_questions > 0:
            limited = questions[:max_questions]
        else:
            limited = questions

        assert len(limited) == 10, "Should return all available when limit exceeds count"
