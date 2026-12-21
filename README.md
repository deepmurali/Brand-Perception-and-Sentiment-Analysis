> **Fork note.** This is my fork of [IsaacBurns7/Brand-Perception-and-Sentiment-Analysis](https://github.com/IsaacBurns7/Brand-Perception-and-Sentiment-Analysis), a team project built with several collaborators. I forked it so my work on it is visible on my profile. The original repository holds the full project and its complete history. This section covers the parts I built.

# My contributions

## Project in one paragraph

The project analyzes how brands are perceived in text. It extracts brand mentions from news articles, models topics, classifies sentiment, and extracts aspect level opinions such as which feature of a product a sentence praises or criticizes. I worked on the sentiment modeling, the exploratory data analysis behind it, the aspect based sentiment analysis (ABSA) module, and I helped with the topic modeling.

## What I built

### 1. Exploratory data analysis
- Wrote a reusable EDA toolkit (`EDA/eda_utils.py`, later `notebooks/eda_helpers.py`) that produces consistent plots and text reports per dataset, so results from different datasets are not mixed together.
- Analyzed the brand tweet dataset, a binary sentiment dataset, Sentiment140 and a Reddit comments set in separate notebooks, plus notebooks that compare datasets side by side. Looked at class balance, text length by class, top entities and hashtags, and TF-IDF feature distributions and correlations.

### 2. Sentiment model training pipeline
- Built a two stage training setup. Stage 1 pretrains on a large binary sentiment set. Stage 2 fine tunes on three class brand sentiment (negative, neutral, positive).
- Wrote `prepare_datasets.py` to standardize five differently formatted sources into consistent stage 1, stage 2 and evaluation files.
- Extended `train.py` to fine tune DistilBERT, RoBERTa, BERTweet and DeBERTa through one model factory, kept a TF-IDF plus logistic regression baseline, and added a `--save-steps` flag for step level checkpointing on long runs.
- Evaluated on two held out sets: a 3,534 example test set and a separately labeled 516 example manual set from 2009.

### 3. Aspect based sentiment analysis
- Added the `models/absa/` module for aspect triplet extraction (aspect term, opinion term, sentiment) using the EMCGCN architecture through PyABSA, with training, evaluation and prediction entry points.
- Wrote a converter that turns the MAMS dataset into the ASTE format the model expects, and assembled the integrated ABSA datasets (ACOS, APC, ASTE, ATEPC and others) the module trains on.
- Added scripts to evaluate the ABSA model and to upload trained models.

### 4. Topic modeling
- Helped with the topic modeling component, which groups news articles into themes using LDA and BERTopic. The code lives in `models/Topic-Modeling/`.
- Ran and tuned the LDA and BERTopic models, comparing settings to find configurations that produce coherent topics.
- Evaluated topic quality for both approaches, using the evaluation scripts in the same folder (`LDA_evaluate.py`, `bertopic_evaluate.py`).

### 5. Evaluation and visuals
- Wrote `scripts/generate_visuals.py`, which builds 13 figures from one metrics report: macro F1 and accuracy comparisons, per class F1, confusion matrices, precision and recall breakdowns, metric heatmaps and a model size versus F1 plot.

## Results

Macro F1 after stage 2 fine tuning, in percent:

| Model | Parameters | Test set (n=3,534) | Manual set (n=516) |
| --- | --- | --- | --- |
| DistilBERT | about 67M | 80.1 | 76.3 |
| RoBERTa | about 125M | 80.1 | 78.0 |
| BERTweet | about 135M | 73.8 | 64.9 |

<p align="center">
  <img src="visuals/01_macro_f1_comparison.png" width="48%" alt="Macro F1 for all models on both test sets">
  <img src="visuals/13_model_size_vs_f1.png" width="48%" alt="Model size versus macro F1">
</p>

What the results show:
- DistilBERT matches RoBERTa on the larger test set with roughly half the parameters, so the smaller model is the better cost to accuracy choice there.
- RoBERTa generalizes better to the independently labeled manual set, by 1.7 points of macro F1.
- BERTweet, despite being pretrained on tweets, was the weakest model in this setup and fell furthest on the manual set.
- The neutral class is the hardest for every model. For RoBERTa on the larger test set, about 74% of neutral examples are classified correctly versus 82% for negative and 85% for positive, with neutral errors split between the other two classes.

<p align="center">
  <img src="visuals/06_confusion_matrix_roberta_sa.png" width="48%" alt="RoBERTa confusion matrix on the test set">
  <img src="visuals/11_all_metrics_heatmap_sa.png" width="48%" alt="All metrics heatmap on the test set">
</p>

## Tools
Python, PyTorch, Hugging Face Transformers, scikit-learn, PyABSA, pandas, matplotlib, seaborn, Jupyter.

## Running it
See the original project README below for setup and usage.

---
# Brand perception and sentiment analysis

Baseline **TF-IDF + logistic regression** sentiment models for brand-directed tweets, with optional **Hugging Face** backends (DistilBERT, BERTweet) for experiments defined in `models/sentiment/model_factory.py`.

## Layout

| Path | Purpose |
|------|---------|
| `data/datasets/` | CSV datasets (e.g. Twitter sentiment, processed GoEmotions splits) |
| `data/processed/` | Train/val splits and derived tables from preprocessing |
| `notebooks/` | Exploratory analysis (e.g. GoEmotions EDA) |
| `models/sentiment/` | Training, evaluation, prediction, config, preprocessing |
| `artifacts/` | Trained weights, reports (gitignored; regenerate locally) |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train the sklearn baseline

```bash
python -m models.sentiment.train
```

## Predict

Single-call API (from Python): `from models.sentiment.predict import predict_sentiment`.

Batch CSV (sklearn joblib model):

```bash
python -m models.sentiment.predict sklearn-batch --input-path data/datasets/twitter-sentiment/Dataset\ -\ Test.csv --output-path data/processed/twitter_sentiment_test_with_predictions.csv
```

Batch CSV (saved Hugging Face sequence classifier directory):

```bash
python -m models.sentiment.predict hf-batch --model-path /path/to/saved_hf_model --input-path data/datasets/gomotions_processed/goemotions_test.csv --output-path predictions.csv
```

## Sample entry point

```bash
python main.py
# Brand Perception & Sentiment Analysis

News article pipeline for brand extraction, topic modelling, sentiment analysis, and aspect-based sentiment extraction.

## Structure

```
models/
  absa/           — PyABSA EMCGCN triplet extraction wrapper
  NER/            — brand entity extraction (spaCy + rules)
  Topic-Modeling/ — LDA topic modelling
```

## ABSA

The pipeline supports multi-aspect extraction with PyABSA using the Hugging Face checkpoint `deepakm10/brand-absa-emcgcn`.

Install dependencies:

```bash
pip install pyabsa
```

Control ABSA with:

```bash
export BRAND_PERCEPTION_ENABLE_ABSA=1
export BRAND_PERCEPTION_ABSA_MODEL=deepakm10/brand-absa-emcgcn
```

If ABSA is disabled or the model fails, the pipeline falls back to the existing stub sentiment behavior and emits a default `aspect` of `general`.

Run the local demo again:

```bash
python demo_integration.py
```

Run the API:

```bash
uvicorn api.app:app --reload
```

Run the Streamlit dashboard:

```bash
streamlit run dashboard.py
```

If the API is not running, the dashboard will fall back to built-in sample data so the layout remains usable for demos and presentation prep.

Test API endpoints:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/analytics/summary
curl http://127.0.0.1:8000/analytics/topics
curl http://127.0.0.1:8000/analytics/aspects
curl "http://127.0.0.1:8000/analytics/timeseries?rolling_window_days=7"
```

## NER

Runs after `news_dailyworker.Preprocessing().runner()`. Adds `ner_brands` and `ner_raw_json` columns to the daily article CSV.

```python
from models.NER.ner_pipeline import NERPipeline
import pandas as pd

df = pd.read_csv("data/dailyworker/2025-01-15.csv")
df = NERPipeline().run_on_dataframe(df)
```

Evaluate:

```bash
python -m models.NER.evaluate_ner
python -m models.NER.evaluate_ner --csv path/to/rating.csv
```
