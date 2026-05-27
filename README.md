# NLP Text Classification Pipeline

**Production NLP classifier — spaCy preprocessing + TF-IDF + SVM/LogReg + Hugging Face zero-shot fallback.**

[![CI](https://github.com/adekolaolagunju024/nlp-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/adekolaolagunju024/nlp-classifier/actions)
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)

## Architecture

```
Raw text
    │
    ▼
spaCy Preprocessing
(tokenise → lemmatise → remove stopwords/punctuation)
    │
    ▼
TF-IDF Vectoriser (bigrams, 10k features, sublinear TF)
    │
    ▼
┌──────────────────────────────┐
│  Traditional ML Models       │
│  ├── LinearSVC (SVM)         │
│  └── Logistic Regression     │
└──────────────────────────────┘
    │
    ▼
┌──────────────────────────────┐
│  Zero-Shot Extension         │
│  Hugging Face BART-MNLI      │
│  (no training data needed)   │
└──────────────────────────────┘
    │
    ▼
FastAPI REST Endpoint (/classify)
    │
    ▼
Docker Container (AWS EKS / Azure ACI)
```

## Results

| Model | Test Accuracy | CV Score (3-fold) |
|-------|--------------|-------------------|
| LinearSVC | **81%** | 0.78 ± 0.04 |
| Logistic Regression | 76% | 0.74 ± 0.05 |
| Zero-shot (BART) | ~72% | N/A (no training) |

## Quick Start

```bash
git clone https://github.com/adekolaolagunju024/nlp-classifier
cd nlp-classifier
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Train models
python -m src.classifier

# Start API server
uvicorn api:app --reload --port 8001
# Docs at http://localhost:8001/docs
```

## Docker

```bash
docker build -t nlp-classifier .
docker run -p 8001:8001 nlp-classifier
```

## API Usage

```bash
# Classify texts
curl -X POST http://localhost:8001/classify \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Company reports record profits", "Market crash wipes out gains"]}'

# Response
{
  "predictions": [
    {"text": "Company reports record profits", "label": "positive", "confidence": 0.87},
    {"text": "Market crash wipes out gains",   "label": "negative", "confidence": 0.91}
  ],
  "model": "tfidf-svm",
  "count": 2
}
```

## Project Structure

```
nlp-classifier/
├── src/
│   ├── classifier.py      # Core NLPClassifier class, TF-IDF + SVM/LR pipeline
│   └── zero_shot.py       # Hugging Face zero-shot classifier
├── tests/
│   └── test_classifier.py # pytest unit tests
├── api.py                 # FastAPI inference endpoint
├── Dockerfile             # Multi-stage production build
├── requirements.txt
└── .github/workflows/ci.yml  # GitHub Actions CI (test → build → Trivy scan)
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| NLP Preprocessing | spaCy (en_core_web_sm) |
| Feature Extraction | scikit-learn TF-IDF (bigrams) |
| ML Models | LinearSVC, Logistic Regression |
| Zero-Shot | Hugging Face Transformers (BART-MNLI) |
| API Serving | FastAPI + Uvicorn |
| Containerisation | Docker (multi-stage) |
| Security Scanning | Snyk SAST + Trivy |
| CI/CD | GitHub Actions |

---

*Built by Adekola Olagunju — MSc Computer Science (Distinction), Ulster University 2025*
