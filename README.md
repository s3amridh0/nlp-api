# TruthLens Backend

AI-powered fake news detection API built with Python, Flask, HuggingFace Transformers, and NLP models.

This backend analyzes news text and returns:

- Fake news probability
- Political bias detection
- Clickbait score
- Linguistic NLP features
- Influential/highlighted words
- Metadata for frontend visualization

---

# Tech Stack

- Python
- Flask
- HuggingFace Transformers
- PyTorch
- NLTK
- TextBlob

---

# Models Used

## Fake News Detection

Model:
`mrm8488/bert-tiny-finetuned-fake-news-detection`

## Political Bias Detection

Model:
`bucketresearch/politicalBiasBERT`

## Clickbait Detection

Model:
`valurank/distilroberta-clickbait`

---

# Project Structure

backend/
├── app.py
├── requirements.txt
│
├── modules/
│   ├── fake_detector.py
│   ├── political_bias_detector.py
│   ├── clickbait_detector.py
│   ├── text_features.py
│   ├── token_highlighter.py
│   └── news_analyzer.py
│
├── routes/
│   ├── __init__.py
│   └── analyze.py
│
└── utils/
    └── helpers.py

---

# Requirements

- Python 3.10+
- pip
- internet connection (first run only)

---

# Setup Guide

## 1. Clone Repository

```bash
git clone YOUR_REPO_URL
```

```bash
cd backend
```

---

# 2. Create Virtual Environment

## Mac/Linux

```bash
python3 -m venv venv
```

Activate:

```bash
source venv/bin/activate
```

---

## Windows

```bash
python -m venv venv
```

Activate:

```bash
venv\Scripts\activate
```

---

# 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 4. Install PyTorch

## CPU Version

```bash
pip install torch torchvision torchaudio
```

## CUDA GPU Version

Visit:

https://pytorch.org/get-started/locally/

and select your CUDA version.

---

# 5. Download NLTK Data

Open Python shell:

```bash
python
```

Run:

```python
import nltk

nltk.download("punkt")

nltk.download("brown")

nltk.download("wordnet")

nltk.download("averaged_perceptron_tagger")
```

Exit shell:

```python
exit()
```

---

# 6. First Run Model Download

The first API run automatically downloads HuggingFace models.

This may take several minutes depending on internet speed.

Downloaded models are cached locally afterward.

---

# Running The API

Start Flask server:

```bash
python app.py
```

Expected output:

```txt
* Running on http://127.0.0.1:5000
```

---

# API Endpoint

POST:

```txt
/api/analyze
```

---

# Request Example

Content-Type:

```txt
multipart/form-data
```

Field:

```txt
text
```

---

# Example Fetch Request

```ts
const formData = new FormData();

formData.append("text", text);

const response = await fetch(
  "http://localhost:5000/api/analyze",
  {
    method: "POST",
    body: formData,
  }
);

const data = await response.json();
```

---

# Example API Response

```json
{
  "verdict": {
    "label": "Likely Fake",
    "fake_probability": 0.82,
    "real_probability": 0.18
  },

  "bias": {
    "label": "Right-Leaning",
    "score": 0.74,
    "confidence": 0.74,

    "indicators": [
      {
        "text": "media",
        "score": 0.81
      },
      {
        "text": "border",
        "score": 0.76
      }
    ]
  },

  "original_text": "example news text",

  "tokens": [
    {
      "text": "media",
      "start": 24,
      "end": 29,
      "type": "bias_right",
      "label": "Right-Leaning",
      "confidence": 0.81,
      "severity": "medium"
    }
  ],

  "features": {
    "clickbait_score": 0.72,
    "subjectivity": 0.61,
    "caps_ratio": 0.12,
    "exclamation_ratio": 0.08,
    "polarity": -0.34,
    "readability_score": 61.2,
    "avg_sentence_length": 18.1,
    "word_count": 142,
    "hedge_word_count": 4,
    "named_entity_ratio": 0.12
  },

  "meta": {
    "model_version": "fakenews-v1.0.0",
    "inference_ms": 128,
    "word_count": 142
  }
}
```

---

# Frontend Compatibility

The API response is designed for the React frontend:

- VerdictCard
- BiasCard
- HighlightedText
- FeaturesCard

---

# Notes

- First startup is slower because models download automatically.
- CPU inference works fine but GPU is recommended for faster inference.
- Attention-based token highlighting is approximate and not perfect explainability.

---

# Future Improvements

- SHAP explainability
- Integrated gradients
- Multi-language support
- News source credibility scoring
- RAG-based fact verification
- Article URL scraping
- Multi-modal analysis (image + text)

---
