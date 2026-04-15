# Submission Artifacts

## Contents

| File | Description | Status |
|------|-------------|--------|
| `manuscript.tex` | Anonymized manuscript (double-blind) | Ready |
| `manuscript.pdf` | Compiled manuscript | **NEEDS COMPILATION** |
| `titlepage.tex` | Separate title page with author info | Ready |
| `titlepage.pdf` | Compiled title page | **NEEDS COMPILATION** |
| `references.bib` | BibTeX bibliography (17 entries) | Ready |
| `paper_tradeoff_clean.png` | Fig 1: Quality-latency tradeoff | Ready |
| `paper_latency.png` | Fig 2: Latency comparison | Ready |
| `fig_docquality.png` | Fig 3: Document quality distribution | Ready |

## Source Files Used

- **Primary source**: `paper/conference.tex` (most complete, latest version with OCR-aware quality section)
- **Bibliography**: `paper/references.bib` (17 BibTeX entries, all cited)
- **Figures**: 3 PNG files from `paper/` directory

## Anonymization

The manuscript **is anonymized** for double-blind review:
- Author names replaced with "Anonymous Author(s)"
- Affiliations removed
- Email addresses removed
- Acknowledgment section omitted
- Self-identifying references to "LocalRAG" kept as third-person citations (no "our prior work LocalRAG" phrasing)

The title page contains the full author information separately.

## Compilation Instructions

No LaTeX compiler was available on the build machine. Compile using one of these methods:

### Option A: Overleaf (Recommended)

1. Create a new Overleaf project
2. Upload ALL files from this folder into the project root:
   - `manuscript.tex`
   - `references.bib`
   - `paper_tradeoff_clean.png`
   - `paper_latency.png`
   - `fig_docquality.png`
3. Set `manuscript.tex` as the main document
4. Compile (Overleaf auto-detects BibTeX)
5. Download the PDF as `manuscript.pdf`
6. Create a second project with just `titlepage.tex`, compile, download as `titlepage.pdf`

### Option B: Command Line (pdflatex + bibtex)

```bash
cd submission_artifacts

# Compile manuscript
pdflatex -interaction=nonstopmode manuscript.tex
bibtex manuscript
pdflatex -interaction=nonstopmode manuscript.tex
pdflatex -interaction=nonstopmode manuscript.tex

# Compile title page
pdflatex -interaction=nonstopmode titlepage.tex
```

### Option C: latexmk

```bash
cd submission_artifacts
latexmk -pdf manuscript.tex
pdflatex titlepage.tex
```

### Option D: Docker

```bash
cd submission_artifacts
docker run --rm -v "$(pwd):/work" -w /work texlive/texlive:latest bash -c \
  "pdflatex -interaction=nonstopmode manuscript.tex && \
   bibtex manuscript && \
   pdflatex -interaction=nonstopmode manuscript.tex && \
   pdflatex -interaction=nonstopmode manuscript.tex && \
   pdflatex -interaction=nonstopmode titlepage.tex"
```

## Assumptions

1. Target journal assumed to be double-blind (manuscript anonymized accordingly). If the journal is single-blind or non-blind, merge author info back into manuscript.tex.
2. IEEE conference format (`\documentclass[conference]{IEEEtran}`) used for manuscript, standard article format for title page.
3. All 17 bibliography entries are cited in the manuscript body.
4. Three figures (PNG format) are referenced and included.

## Warnings / Unresolved Issues

- **PDFs not pre-compiled**: No LaTeX compiler (pdflatex, latexmk, tectonic) was found on the local system, and Docker Desktop was not running. The .tex sources are complete and verified to be internally consistent (all \cite keys match \bibitem entries, all \ref match \label, all figure files present).
- **IEEEtran.cls**: Required for manuscript compilation. Available by default on Overleaf and in standard TeX Live/MiKTeX installations.
- The `paper_metrics.png` figure from the older paper version is NOT referenced in this manuscript version (it was in an earlier draft only).
