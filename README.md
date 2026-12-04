# Comparing-NLP-Methods-for-News-Article-Summarization

The final project compares three approaches to automatic summarization of news articles: a rule-based baseline, a statistical ranking method, and a pretrained summarization model.

**Team:** Om Patel, Advait Dharampal, Maya Borkar, Yash Patel

## Task & Data

We will generate short summaries of news articles and compare them to human-written ones.

- **Dataset:** [CNN/DailyMail 3.0.0] (https://huggingface.co/datasets/abisee/cnn_dailymail/tree/main/3.0.0)
- **Version:** 1.0.0: Contains ~287k train / 13k validation / 11k test articles

## Methodology

Lead-3 Rule-Based Baseline: a simple extractive baseline that returns the first three sentences of each article as its summary

TextRank: sentences will be represented using TF-IDF features, and cosine similarity will be used to measure similarity between sentences, and TextRank ranks them to find the most important ones

BART: generating new sentences using a pretrained summarization model 

## Evaluation

- **ROUGE-1, ROUGE-2, ROUGE-L**: overlap with the reference summaries
- **Runtime / computational cost** per method
- **Factual consistency**: manual review of a sample of summaries for wrong names, numbers, or claims

## Setup

```bash
git clone https://github.com/omp004/Comparing-NLP-Methods-for-News-Article-Summarization.git
cd Comparing-NLP-Methods-for-News-Article-Summarization
pip install -r requirements.txt
```

Running Lead3: 
```bash
python -m src.extractive.lead3_baseline
```

Running TextRank: 
```bash
python -m src.extractive.text_rank
```

Running BART (abstractive, `facebook/bart-large-cnn`):
```bash
python -m src.abstractive.bart --split test                    # full test run, writes data/bart/test.jsonl
python -m src.abstractive.bart --split validation --limit 20   # quick check
python -m src.abstractive.tune_bart --limit 200                # generation-parameter tuning on validation
```
- Uses CUDA, Apple MPS, or CPU automatically. Output is saved per batch, so rerunning the same command resumes.
- Writes `{"id", "bart", "highlight", ...}` per article, which the shared evaluation scores with the key `"bart"`.
- Runtime stats go to `results/bart_runtime_<split>.json`, and tuning results to `results/bart_tuning.csv`.
- Tuning on 200 validation articles: all 7 decoding configs scored within 0.007 mean ROUGE of each other,
  while runtime ranged from 0.43 s/article (greedy) to 2.29 s/article (6 beams) on a T4.
- BART-large runs at ~8–10 s/article on an Apple M1, so our BART results were generated on Colab (T4 GPU):
  see `notebooks/bart_colab.ipynb`.
- On macOS 14, use `torch==2.9.1` (pinned in `requirements.txt`). Newer builds crash on MPS with an `NSException`.
- BART's test summaries are committed at `data/bart/test.jsonl` (2,000 rows, same order as `data/processed/test.jsonl`),
  so the team can evaluate and analyze them without regenerating them (~50 min on a T4 GPU).


## Results

TBD

## Tools
Python, Hugging Face datasets and transformers, PyTorch, scikit-learn, NetworkX-learn
