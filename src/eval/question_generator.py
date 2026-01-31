"""Deterministic question generation from extracted chunks (no LLM required)."""

import json
import re
import random
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from loguru import logger
from rich.console import Console
from rich.table import Table

from .question_schema import Question, QuestionSet, Evidence, save_questions

console = Console()


@dataclass
class GeneratorConfig:
    """Configuration for question generation."""
    seed: int = 42
    arxiv_count: int = 30
    annual_report_count: int = 70
    unanswerable_count: int = 20
    max_answer_len: int = 300
    min_chunk_len: int = 100


# Patterns for extracting key information
DEFINITION_PATTERNS = [
    r"(\w+(?:\s+\w+){0,3})\s+(?:is|are|refers to|means|defined as)\s+([^.]+\.)",
    r"(\w+(?:\s+\w+){0,3})\s*[:–-]\s*([^.]+\.)",
]

NUMERIC_PATTERNS = [
    r"(\d[\d,\.]+)\s*(%|percent|million|billion|crore|lakhs?|rupees?|Rs\.?|INR|\$|USD)",
    r"(Rs\.?\s*[\d,\.]+(?:\s*(?:crore|million|billion|lakhs?))?)",
    r"(\d{4}(?:-\d{2,4})?)\s*(?:fiscal|financial|year|FY)",
]

METRIC_KEYWORDS = [
    "revenue", "profit", "income", "sales", "ebitda", "margin", "growth",
    "dividend", "eps", "earnings", "assets", "liabilities", "equity",
    "cash flow", "capex", "roce", "roe", "csr", "employees", "units",
]

ARXIV_KEYWORDS = [
    "model", "method", "algorithm", "dataset", "accuracy", "performance",
    "result", "experiment", "contribution", "propose", "demonstrate",
    "equation", "theorem", "proof", "analysis", "wave", "electron",
    "spin", "current", "helix", "helical", "chirality", "coupling",
]


def load_chunk_lookup(path: Path) -> dict:
    """Load chunk lookup JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def group_chunks_by_pdf(chunks: dict) -> dict[str, list[dict]]:
    """Group chunks by source PDF."""
    grouped = {}
    for chunk in chunks.values():
        pdf = chunk.get('source_pdf', 'unknown')
        if pdf not in grouped:
            grouped[pdf] = []
        grouped[pdf].append(chunk)
    return grouped


def is_arxiv_pdf(filename: str) -> bool:
    """Check if filename looks like an arXiv paper."""
    return bool(re.match(r'\d{4}\.\d+', filename))


def is_annual_report(filename: str) -> bool:
    """Check if filename looks like an annual report."""
    lower = filename.lower()
    return any(kw in lower for kw in ['annual', 'report', 'ar-', 'ar_'])


def extract_answer_from_text(text: str, pattern: str, max_len: int = 300) -> Optional[tuple[str, str]]:
    """Extract potential answer from text using pattern. Returns (answer, snippet)."""
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        answer = match.group(0).strip()
        if len(answer) > max_len:
            answer = answer[:max_len]
        # Get surrounding context as snippet
        start = max(0, match.start() - 50)
        end = min(len(text), match.end() + 50)
        snippet = text[start:end].strip()
        return answer, snippet
    return None


def generate_section_question(chunk: dict, rng: random.Random) -> Optional[Question]:
    """Generate question from section heading chunk."""
    section_path = chunk.get('section_path', [])
    text = chunk.get('text', '')

    if not section_path or len(text) < 50:
        return None

    heading = section_path[-1] if section_path else ""
    if not heading or len(heading) < 5:
        return None

    # Clean heading
    heading_clean = re.sub(r'^#+\s*', '', heading).strip()

    templates = [
        f"What is discussed in the section '{heading_clean}'?",
        f"What are the main points covered in '{heading_clean}'?",
        f"Summarize the content of the '{heading_clean}' section.",
    ]

    question_text = rng.choice(templates)

    # Extract first 2-3 sentences as answer
    sentences = re.split(r'(?<=[.!?])\s+', text)
    answer_sentences = sentences[:3] if len(sentences) > 3 else sentences
    answer = ' '.join(answer_sentences).strip()
    if len(answer) > 300:
        answer = answer[:297] + "..."

    return Question(
        qid="",  # Will be assigned later
        pdf_set=[chunk['source_pdf']],
        question=question_text,
        answer=answer,
        answerable=True,
        evidence=[Evidence(
            pdf=chunk['source_pdf'],
            page=chunk.get('page_span', [None])[0] if chunk.get('page_span') else None,
            span=answer[:200],
            chunk_id=chunk.get("chunk_id"),
        )],
        category="section",
        difficulty="medium",
    )


def generate_definition_question(chunk: dict, rng: random.Random) -> Optional[Question]:
    """Generate question from definition patterns."""
    text = chunk.get('text', '')

    for pattern in DEFINITION_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match and len(match.groups()) >= 2:
            term = match.group(1).strip()
            definition = match.group(2).strip()

            if len(term) < 3 or len(definition) < 20:
                continue

            templates = [
                f"What is {term}?",
                f"How is {term} defined in the document?",
                f"Define {term} as described in the text.",
            ]

            return Question(
                qid="",
                pdf_set=[chunk['source_pdf']],
                question=rng.choice(templates),
                answer=definition[:300],
                answerable=True,
                evidence=[Evidence(
                    pdf=chunk['source_pdf'],
                    page=chunk.get('page_span', [None])[0] if chunk.get('page_span') else None,
                    span=match.group(0)[:200],
                    chunk_id=chunk.get("chunk_id"),
                )],
                category="definition",
                difficulty="easy",
            )
    return None


def generate_numeric_question(chunk: dict, rng: random.Random) -> Optional[Question]:
    """Generate question from numeric data."""
    text = chunk.get('text', '')

    for pattern in NUMERIC_PATTERNS:
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        if matches:
            match = rng.choice(matches)
            value = match.group(0).strip()

            # Find context around the number
            start = max(0, match.start() - 100)
            end = min(len(text), match.end() + 50)
            context = text[start:end]

            # Try to find what the number refers to
            metric_found = None
            for metric in METRIC_KEYWORDS:
                if metric in context.lower():
                    metric_found = metric
                    break

            if metric_found:
                templates = [
                    f"What is the {metric_found} value mentioned in the document?",
                    f"According to the document, what is the {metric_found}?",
                ]
            else:
                templates = [
                    f"What numeric value is mentioned regarding '{context[:50]}...'?",
                ]

            return Question(
                qid="",
                pdf_set=[chunk['source_pdf']],
                question=rng.choice(templates),
                answer=value,
                answerable=True,
                evidence=[Evidence(
                    pdf=chunk['source_pdf'],
                    page=chunk.get('page_span', [None])[0] if chunk.get('page_span') else None,
                    span=context[:200],
                    chunk_id=chunk.get("chunk_id"),
                )],
                category="numeric",
                difficulty="medium",
            )
    return None


def generate_table_question(chunk: dict, rng: random.Random) -> Optional[Question]:
    """Generate question from table chunk."""
    text = chunk.get('text', '')
    chunk_type = chunk.get('chunk_type', '')

    if chunk_type != 'table' and '|' not in text:
        return None

    # Parse table rows
    lines = [l.strip() for l in text.split('\n') if '|' in l]
    if len(lines) < 2:
        return None

    # Try to extract header
    header_line = lines[0]
    headers = [h.strip() for h in header_line.split('|') if h.strip()]

    if not headers:
        return None

    # Find a data row with values
    data_rows = [l for l in lines[1:] if not re.match(r'^[\|\-\s:]+$', l)]
    if not data_rows:
        return None

    data_row = rng.choice(data_rows)
    values = [v.strip() for v in data_row.split('|') if v.strip()]

    if len(values) >= 2 and len(headers) >= 2:
        col_idx = rng.randint(0, min(len(headers), len(values)) - 1)
        row_label = values[0] if values else "the row"
        col_label = headers[col_idx] if col_idx < len(headers) else "column"
        answer = values[col_idx] if col_idx < len(values) else values[-1]

        templates = [
            f"According to the table, what is the {col_label} for {row_label}?",
            f"What value is shown in the table for {row_label} under {col_label}?",
        ]

        return Question(
            qid="",
            pdf_set=[chunk['source_pdf']],
            question=rng.choice(templates),
            answer=answer[:200],
            answerable=True,
            evidence=[Evidence(
                pdf=chunk['source_pdf'],
                page=chunk.get('page_span', [None])[0] if chunk.get('page_span') else None,
                span=data_row[:200],
                chunk_id=chunk.get("chunk_id"),
            )],
            category="table",
            difficulty="medium",
        )
    return None


def generate_factual_question(chunk: dict, rng: random.Random, keywords: list[str]) -> Optional[Question]:
    """Generate factual question based on keywords found in text."""
    text = chunk.get('text', '')

    found_keywords = [kw for kw in keywords if kw.lower() in text.lower()]
    if not found_keywords:
        return None

    keyword = rng.choice(found_keywords)

    # Find sentence containing keyword
    sentences = re.split(r'(?<=[.!?])\s+', text)
    relevant = [s for s in sentences if keyword.lower() in s.lower()]

    if not relevant:
        return None

    sentence = rng.choice(relevant)

    templates = [
        f"What does the document say about {keyword}?",
        f"Describe the {keyword} mentioned in the text.",
        f"What information is provided about {keyword}?",
    ]

    return Question(
        qid="",
        pdf_set=[chunk['source_pdf']],
        question=rng.choice(templates),
        answer=sentence[:300],
        answerable=True,
        evidence=[Evidence(
            pdf=chunk['source_pdf'],
            page=chunk.get('page_span', [None])[0] if chunk.get('page_span') else None,
            span=sentence[:200],
            chunk_id=chunk.get("chunk_id"),
        )],
        category="factual",
        difficulty="easy",
    )


def generate_unanswerable_questions(
    chunks: dict,
    count: int,
    rng: random.Random,
) -> list[Question]:
    """Generate unanswerable questions."""
    questions = []
    pdfs = list(set(c['source_pdf'] for c in chunks.values()))

    # Fake entities/years not in documents
    fake_entities = [
        "CEO's favorite color",
        "2030 fiscal year projections",
        "competitor analysis",
        "employee satisfaction survey results",
        "customer complaint statistics",
        "marketing budget breakdown",
        "product recall incidents",
        "lawsuit settlements",
        "patent applications filed in 2025",
        "environmental impact assessment from 2019",
        "quantum computing integration plans",
        "cryptocurrency holdings",
        "metaverse strategy",
        "AI ethics committee decisions",
        "supply chain disruption costs for 2023",
    ]

    fake_metrics = [
        "customer acquisition cost",
        "net promoter score",
        "employee turnover rate by department",
        "R&D spending as percentage of revenue in Q3",
        "social media engagement metrics",
    ]

    templates = [
        "What is the {entity}?",
        "Describe the {entity} mentioned in the document.",
        "What are the details about {entity}?",
        "How does the document explain {entity}?",
    ]

    all_fakes = fake_entities + fake_metrics
    rng.shuffle(all_fakes)

    for i, fake in enumerate(all_fakes[:count]):
        template = rng.choice(templates)
        question_text = template.format(entity=fake)

        questions.append(Question(
            qid="",
            pdf_set=pdfs,
            question=question_text,
            answer="",
            answerable=False,
            evidence=[],
            category="unanswerable",
            difficulty="hard",
        ))

    return questions


def generate_questions_for_pdf(
    chunks: list[dict],
    target_count: int,
    rng: random.Random,
    keywords: list[str],
) -> list[Question]:
    """Generate questions for a specific PDF's chunks."""
    questions = []

    # Shuffle chunks
    shuffled = chunks.copy()
    rng.shuffle(shuffled)

    # Generators to try (in order of preference)
    generators = [
        ('section', generate_section_question),
        ('table', generate_table_question),
        ('numeric', generate_numeric_question),
        ('definition', generate_definition_question),
    ]

    # First pass: use specialized generators
    for chunk in shuffled:
        if len(questions) >= target_count:
            break

        for gen_name, gen_func in generators:
            if len(questions) >= target_count:
                break

            try:
                q = gen_func(chunk, rng)
                if q and q.answer and len(q.answer) > 10:
                    questions.append(q)
                    break
            except Exception as e:
                logger.debug(f"Generator {gen_name} failed: {e}")

    # Second pass: factual questions if needed
    for chunk in shuffled:
        if len(questions) >= target_count:
            break

        try:
            q = generate_factual_question(chunk, rng, keywords)
            if q and q.answer:
                questions.append(q)
        except Exception:
            pass

    return questions


def generate_questions(
    chunk_lookup_path: Path,
    output_path: Path,
    config: Optional[GeneratorConfig] = None,
) -> QuestionSet:
    """
    Generate evaluation questions from chunk lookup.

    Args:
        chunk_lookup_path: Path to chunk_lookup.json
        output_path: Path to save questions.jsonl
        config: Generation configuration

    Returns:
        QuestionSet with generated questions
    """
    if config is None:
        config = GeneratorConfig()

    rng = random.Random(config.seed)

    # Load chunks
    logger.info(f"Loading chunks from {chunk_lookup_path}")
    chunks = load_chunk_lookup(chunk_lookup_path)
    logger.info(f"Loaded {len(chunks)} chunks")

    # Group by PDF
    by_pdf = group_chunks_by_pdf(chunks)

    all_questions = []

    # Generate for each PDF type
    for pdf_name, pdf_chunks in by_pdf.items():
        if is_arxiv_pdf(pdf_name):
            target = config.arxiv_count
            keywords = ARXIV_KEYWORDS
            logger.info(f"Generating {target} questions for arXiv: {pdf_name}")
        elif is_annual_report(pdf_name):
            target = config.annual_report_count
            keywords = METRIC_KEYWORDS
            logger.info(f"Generating {target} questions for Annual Report: {pdf_name}")
        else:
            target = 20  # Default
            keywords = METRIC_KEYWORDS + ARXIV_KEYWORDS
            logger.info(f"Generating {target} questions for: {pdf_name}")

        pdf_questions = generate_questions_for_pdf(
            pdf_chunks,
            target,
            rng,
            keywords,
        )
        all_questions.extend(pdf_questions)
        logger.info(f"  Generated {len(pdf_questions)} questions for {pdf_name}")

    # Generate unanswerables
    logger.info(f"Generating {config.unanswerable_count} unanswerable questions")
    unanswerables = generate_unanswerable_questions(
        chunks,
        config.unanswerable_count,
        rng,
    )
    all_questions.extend(unanswerables)

    # Assign unique QIDs
    for i, q in enumerate(all_questions, 1):
        q.qid = f"q{i:04d}"

    # Create QuestionSet
    question_set = QuestionSet(
        questions=all_questions,
        metadata={
            "generator": "deterministic_heuristic",
            "seed": config.seed,
            "chunk_count": len(chunks),
        }
    )

    # Save
    save_questions(question_set, output_path)
    logger.info(f"Saved {len(all_questions)} questions to {output_path}")

    return question_set


def print_generation_summary(questions: QuestionSet):
    """Print summary table of generated questions."""
    table = Table(title="Question Generation Summary")
    table.add_column("Category", style="cyan")
    table.add_column("Count", style="green")
    table.add_column("Answerable", style="yellow")

    # Count by category
    categories = {}
    for q in questions.questions:
        cat = q.category
        if cat not in categories:
            categories[cat] = {"total": 0, "answerable": 0}
        categories[cat]["total"] += 1
        if q.answerable:
            categories[cat]["answerable"] += 1

    for cat, counts in sorted(categories.items()):
        table.add_row(cat, str(counts["total"]), str(counts["answerable"]))

    table.add_row("─" * 15, "─" * 8, "─" * 10)
    table.add_row(
        "TOTAL",
        str(len(questions.questions)),
        str(questions.answerable_count)
    )

    console.print(table)
