# Resume Ranking System — Multi-Signal Semantic Resume Screening

> Ranks thousands of resumes against a job description by fusing sentence-embedding similarity, TF-IDF, skill coverage, experience and education into one explainable score — with the evaluation's assumptions stated up front.

![Python](https://img.shields.io/badge/Python-3-blue)
![Sentence-Transformers](https://img.shields.io/badge/Sentence--Transformers-all--MiniLM--L6--v2-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%7C%20NDCG-green)
![Dataset](https://img.shields.io/badge/Dataset-resume--atlas%20%2813%2C389%29-blueviolet)
![License](https://img.shields.io/badge/License-MIT-brightgreen)
[![Open in Colab](https://img.shields.io/badge/Google%20Colab-Open%20Notebook-yellow)](https://colab.research.google.com/github/KartikPalsetty/Resume-Ranking-System/blob/main/Resume_Ranking_System.ipynb)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.png">
  <img alt="Architecture: resume-atlas resumes are preprocessed into TF-IDF and MiniLM text-similarity signals and skill, experience and education profile signals, which ResumeRanker fuses with weights into a 0-100 score and a top-N list evaluated with NDCG and Precision@k" src="assets/architecture-light.png" width="100%">
</picture>

---

## What It Does

Resume Ranking System is a recruiter-side screening engine. Given a free-text job description (plus optional required skills, minimum years of experience and minimum education level), it scores every resume in a pool and returns a ranked shortlist with a **per-signal breakdown**, so a recruiter can see *why* a candidate ranked where they did instead of trusting a single opaque number.

The notebook runs end to end on the public [`ahmedheakl/resume-atlas`](https://huggingface.co/datasets/ahmedheakl/resume-atlas) dataset (13,389 labelled resumes), evaluates ranking quality with NDCG and Precision@k, and demos a real job description.

### Capabilities

| Capability | How |
|------------|-----|
| Semantic matching | `all-MiniLM-L6-v2` sentence embeddings (384-d), cosine similarity to the job description |
| Lexical matching | TF-IDF (unigrams + bigrams, 5,000 features), cosine similarity |
| Skill coverage | Rule-based extraction against an 8-group `SKILL_DATABASE` (programming, frameworks, databases, cloud, data science, soft skills, certifications, education) |
| Experience fit | Regex extraction of "N years of experience" patterns, graded against a minimum |
| Education fit | Keyword-based level (0 = none … 5 = PhD), graded against a minimum |
| Explainable ranking | Weighted fusion of all five signals, min-max scaled to 0–100, with each component kept in the output |
| Evaluation | NDCG, Precision@5, Precision@10 using resume category labels as relevance |
| New resumes | `rank_new_resumes()` scores arbitrary resume texts (PDF upload via `pdfplumber` in Colab) |

---

## Architecture

The whole pipeline lives in one notebook cell and is organised around five stages:

**1. Ingestion** — Load and normalise the dataset:
- Tries a list of Hugging Face resume datasets and keeps the first that loads (`ahmedheakl/resume-atlas` in the saved run)
- Auto-detects the text column and the category column, drops empty rows
- Falls back to a manual CSV/ZIP upload in Colab if no dataset loads

**2. Text processing** — `clean_text()` and `preprocess_text()`:
- Lower-cases, strips URLs, masks emails and 10-digit phone numbers
- NLTK tokenisation, stop-word removal and WordNet lemmatisation

**3. Feature extraction** — Two kinds of signals per resume:
- Text similarity: a fitted `TfidfVectorizer` matrix and `SentenceTransformer` embeddings over the processed text
- Profile: `extract_skills()`, `extract_experience()`, `extract_education_level()`, plus skill and word counts

**4. `ResumeRanker`** — The scoring engine:
- `calculate_skill_match()` — fraction of required skills present in the resume
- `calculate_experience_score()` — 1.0 at or above the minimum, 0.8 at ≥ 70 %, 0.5 at ≥ 50 %, otherwise proportional (floor 0.1)
- `calculate_education_score()` — 1.0 at or above the minimum, 0.7 one level below, otherwise proportional (floor 0.3)
- `rank_resumes()` — weighted sum of the five signals, min-max scaled to 0–100 across the pool, sorted, top-N returned
- `get_candidate_summary()` — compact per-candidate view (score, experience, education, top skills, semantic and skill match)

**5. Evaluation** — Category-based relevance:
- For each of 10 categories, a templated job description is ranked and the top 20 are compared against the category label
- Reports mean NDCG, Precision@5 and Precision@10

---

## Results

All numbers below are copied from the notebook's saved output (CPU run on Colab).

### Ranking quality

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/eval-metrics-dark.png">
  <img alt="Bar chart of category-retrieval evaluation: NDCG 0.9936, Precision@5 0.9800, Precision@10 0.9800" src="assets/eval-metrics-light.png" width="100%">
</picture>

| Metric | Value | What it measures here |
|--------|-------|-----------------------|
| NDCG | **0.9936** | Order quality *within* the top 20 returned resumes, averaged over 10 queries |
| Precision@5 | **0.9800** | 49 of the 50 top-5 slots held a resume from the queried category |
| Precision@10 | **0.9800** | 98 of the 100 top-10 slots held a resume from the queried category |

**How relevance was defined.** There are no human relevance judgements in this dataset. Each query is the sentence *"Looking for a {category} professional with relevant experience and skills in {category} domain."* and a returned resume counts as relevant if its `Category` label equals that category. This is a useful sanity check that the ranker retrieves on-topic resumes, but it is an **easy, optimistic proxy**: the query contains the category name, category names are likely to appear in the resumes themselves, and NDCG is computed only over the 20 returned items, so it does not penalise relevant resumes that were missed. Treat these scores as an upper bound, not as a measure of hiring-quality ranking.

### Demo — Senior Software Engineer job description

Job requirements passed to `rank_resumes()`: skills `python, javascript, react, django, aws, docker`; minimum 5 years of experience; minimum education level 3 (Bachelor). The pool is all 13,389 resumes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo-top10-dark.png">
  <img alt="Horizontal bar chart of the top 10 candidates' final scores, from 100.00 for a Python Developer down to 86.92" src="assets/demo-top10-light.png" width="100%">
</picture>

| Rank | Final score | Experience | Education level | Skill match | Semantic match | Category |
|------|-------------|------------|-----------------|-------------|----------------|----------|
| 1 | 100.00 | 7 yrs | 4 | 100.0 % | 63.9 % | Python Developer |
| 2 | 99.15 | 7 yrs | 4 | 100.0 % | 62.3 % | Python Developer |
| 3 | 98.15 | 6 yrs | 4 | 100.0 % | 62.2 % | Python Developer |
| 4 | 91.06 | 5 yrs | 4 | 100.0 % | 50.7 % | React Developer |
| 5 | 88.87 | 8 yrs | 3 | 83.3 % | 51.4 % | Python Developer |
| 6 | 88.25 | 7 yrs | 4 | 100.0 % | 45.8 % | Java Developer |
| 7 | 87.76 | 6 yrs | 4 | 83.3 % | 55.6 % | Java Developer |
| 8 | 87.70 | 3 yrs | 0 | 100.0 % | 63.2 % | Python Developer |
| 9 | 87.08 | 0 yrs | 4 | 100.0 % | 67.1 % | DotNet Developer |
| 10 | 86.92 | 0 yrs | 3 | 100.0 % | 60.6 % | Python Developer |

Every top-10 candidate is a software-developer profile, which is the behaviour you want. The table also shows the ranker's trade-offs: rank 9 has the highest semantic match but no extracted experience, while rank 6 has the lowest semantic match but satisfies every hard requirement.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo-signals-dark.png">
  <img alt="Grouped bar chart of semantic match and skill match for the top 10 demo candidates" src="assets/demo-signals-light.png" width="100%">
</picture>

The notebook's own chart adds the TF-IDF, experience and education components for the top 5:

<img alt="Notebook output: final scores of the top 10 candidates and a five-signal score breakdown for the top 5" src="assets/notebook-ranking-results.png" width="100%">

### Dataset and model statistics

| Statistic | Value |
|-----------|-------|
| Resumes | 13,389 |
| Largest categories | Education 410, Electrical Engineering 384, Mechanical Engineer 384, Consultant 368, Sales 364 |
| TF-IDF features | 5,000 |
| Embedding dimensions | 384 |
| Average extracted skills per resume | 12.8 |
| Average processed word count | 450 |

---

## Project Structure

```
Resume-Ranking-System/
│
├── Resume_Ranking_System.ipynb     # Complete pipeline (single Colab cell) with saved outputs
│   ├── SKILL_DATABASE              # 8 skill groups used for extraction and matching
│   ├── EXPERIENCE_PATTERNS         # Regexes for "N years of experience"
│   ├── clean_text / preprocess_text
│   ├── extract_skills / extract_experience / extract_education_level
│   ├── ResumeRanker                # Multi-signal scoring and ranking
│   ├── rank_new_resumes            # Rank arbitrary resume texts
│   └── evaluation, demo, interactive mode
│
├── assets/
│   ├── architecture.mmd                       # Mermaid source of the diagram
│   ├── architecture-light.svg / -dark.svg     # Diagram, vector
│   ├── architecture-light.png / -dark.png     # Diagram, raster
│   ├── eval-metrics-light.png / -dark.png     # NDCG / Precision@k chart
│   ├── demo-top10-light.png / -dark.png       # Demo top-10 final scores
│   ├── demo-signals-light.png / -dark.png     # Demo semantic vs skill match
│   └── notebook-ranking-results.png           # Original notebook figure
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart — Google Colab

[![Open in Colab](https://img.shields.io/badge/Google%20Colab-Open%20Notebook-yellow)](https://colab.research.google.com/github/KartikPalsetty/Resume-Ranking-System/blob/main/Resume_Ranking_System.ipynb)

**Step 1** — Open the notebook with the badge above (a GPU is optional; the saved run used CPU)

**Step 2** — Run the cell. It installs its own dependencies, downloads the NLTK data, loads `resume-atlas` from Hugging Face and builds the TF-IDF matrix and embeddings

**Step 3** — Read the evaluation metrics, the top-10 demo and the charts as they print

**Step 4** — At the `Enter command:` prompt, use `rank`, `search`, `stats` or `quit`

---

## Quickstart — Local

```bash
git clone https://github.com/KartikPalsetty/Resume-Ranking-System.git
cd Resume-Ranking-System
pip install -r requirements.txt jupyter
jupyter notebook Resume_Ranking_System.ipynb
```

The cell ends in an interactive `input()` loop, so "Run All" waits at `Enter command:` until you type `quit`.

---

## Usage

### Rank the dataset for a job description

```python
top = ranker.rank_resumes(
    job_description = "Senior Software Engineer, 5+ years, Python, React, AWS ...",
    required_skills = ['python', 'javascript', 'react', 'django', 'aws', 'docker'],
    min_experience  = 5,
    min_education   = 3,      # 0 none, 1 certificate, 2 diploma, 3 bachelor, 4 master, 5 PhD
    top_n           = 10,
)
print(top[['final_score', 'semantic_score', 'tfidf_score', 'skill_score',
           'experience_score', 'education_score', 'Category']])
```

If `required_skills` is `None`, skills are auto-detected from the job description using `SKILL_DATABASE`.

### Rank your own resumes

```python
import pdfplumber
from google.colab import files

uploaded = files.upload()
resume_texts = []
for name in uploaded:
    if name.endswith('.pdf'):
        with pdfplumber.open(name) as pdf:
            resume_texts.append('\n'.join(p.extract_text() or '' for p in pdf.pages))

results = rank_new_resumes("Looking for Python developer with 3+ years experience...",
                           resume_texts, required_skills=['python', 'sql'])
print(results[['final_score', 'experience_years', 'skill_count']])
```

### Inspect one candidate

```python
row = top.iloc[0]
ranker.get_candidate_summary(row)
# {'rank': ..., 'score': ..., 'experience': ..., 'education_level': ...,
#  'top_skills': [...], 'skill_count': ..., 'semantic_score': ..., 'skill_match': ...}
```

---

## Configuration

```python
# Ranking weights (ResumeRanker.rank_resumes default)
weights = {
    'semantic':   0.35,   # MiniLM embedding cosine similarity
    'tfidf':      0.25,   # TF-IDF cosine similarity
    'skills':     0.25,   # share of required skills found
    'experience': 0.10,   # graded vs. min_experience
    'education':  0.05,   # graded vs. min_education
}

TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.95)
SentenceTransformer('all-MiniLM-L6-v2')    # encode(..., batch_size=32)
```

Pass a custom `weights` dict to `rank_resumes()` to re-balance the signals for a given role.

---

## Tech Stack

| Package | Purpose |
|---------|---------|
| `sentence-transformers` | `all-MiniLM-L6-v2` embeddings for semantic matching |
| `scikit-learn` | `TfidfVectorizer`, cosine similarity, `MinMaxScaler`, `ndcg_score` |
| `nltk` | Tokenisation, stop words, WordNet lemmatisation |
| `datasets` | Loading `ahmedheakl/resume-atlas` from Hugging Face |
| `torch` | Backend for the sentence-transformer model |
| `pandas` / `numpy` | Data handling and scoring arrays |
| `matplotlib` / `seaborn` | Charts |
| `tqdm` | Progress bars for feature extraction |
| `pdfplumber` | Extracting text from uploaded PDF resumes |

---

## Honest Limitations

The ranker is a transparent, rule-plus-embedding baseline, not a validated hiring model:

- **The evaluation is a proxy.** Relevance means "same category label as the query", the query is a template containing the category name, and NDCG is computed over the top 20 returned items only. The 0.99 / 0.98 scores show on-topic retrieval, not agreement with recruiters. A graded, human-labelled job–resume set is needed for a real benchmark.
- **The fallback metric values in the code are not results.** If no category produced a relevant hit, the code assigns placeholder values (`avg_ndcg = 0.75`, `avg_p5 = 0.60`, `avg_p10 = 0.50`; on the no-category path `avg_p5 = 0.70`, `avg_p10 = 0.60` and an NDCG default of 0.80). The saved run took the computed path (10/10 categories evaluated), so the numbers above are measured; the placeholders should be removed in a future revision.
- **Skill extraction is substring matching.** `skill in text` means short entries such as `r`, `go`, `ai` or `java` can match inside other words (`java` inside `javascript`); in the demo, all ten top candidates list `java` and nine list `go` among their skills, which is consistent with this. Token-boundary matching or an NER model would be more precise.
- **Experience extraction is noisy.** The regex can grab numbers that are not years of experience; the notebook's experience histogram has an x-axis stretching to about 100,000, so the printed 10.6-year average is not meaningful.
- **Scores are relative.** `final_score` is min-max scaled within each query's pool, so 100 means "best in this pool", not an absolute fit. With a single resume, `rank_new_resumes()` returns 0.
- **Embeddings see preprocessed text.** MiniLM is applied to stop-word-stripped, lemmatised text, which is not the natural-language input it was trained on.
- **Fairness is not addressed.** No bias analysis has been done; rankings should support, not replace, human review.
- **Notebook form.** Everything runs in one Colab cell that ends in an interactive loop; `resume_ranker.pkl` stores only the TF-IDF vectoriser and skill database, not the embeddings.

---

## Roadmap

- [ ] Build a small human-labelled job–resume relevance set and report NDCG@10 and Recall@k against it
- [ ] Remove the hardcoded fallback metric values
- [ ] Word-boundary skill matching and a cleaner experience extractor with sanity bounds
- [ ] Embed raw (not stop-word-stripped) text and compare against the current setup
- [ ] Tune fusion weights on labelled data instead of fixed defaults
- [ ] Add a cross-encoder re-ranker for the top-N shortlist
- [ ] Split the notebook into a `resume_ranker` Python module with tests
- [ ] Simple Streamlit or Gradio front end for uploading resumes and a job description

---

## License

MIT License — see [LICENSE](LICENSE).

---

*Resume Ranking System is a portfolio project demonstrating multi-signal semantic ranking; it is a screening aid, not an automated hiring decision tool.*
