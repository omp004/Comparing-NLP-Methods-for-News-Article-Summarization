# Comparing-NLP-Methods-for-News-Article-Summarization

The final project compares three approaches to automatic summarization of news articles: a rule-based baseline, a statistical ranking method, and a pretrained summarization model.

**Team:** Om Patel, Advait Dharampal, Maya Borkar, Yash Patel

## Task & Data

We generate short summaries of news articles and compare them to the human-written highlights.

- **Dataset:** [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail/tree/main/3.0.0): ~287k train / 13k validation / 11k test articles
- **Working subset** (`src/data/preprocess.py`): 20,000 train / 1,000 validation / 2,000 test, sampled with a fixed seed (42) so everyone uses the same articles

| Split | Articles | Avg article words | Avg article sentences | Avg highlight words | Avg highlight sentences | Compression | Article words (min / max) |
|---|---|---|---|---|---|---|---|
| Train | 20,000 | 684.2 | 29.2 | 48.1 | 3.7 | 14.2× | 37 / 1,902 |
| Validation | 1,000 | 670.2 | 27.1 | 53.9 | 4.1 | 12.4× | 143 / 1,865 |
| Test | 2,000 | 675.3 | 27.5 | 52.0 | 3.9 | 13.0× | 111 / 1,819 |

Only 9 training articles (and none in validation/test) have fewer than 3 sentences, so Lead-3 always has 3 sentences to use.

**Preprocessing decisions**
- Collapse newlines and repeated whitespace into single spaces.
- Remove the stray ` .` paragraph markers in Daily Mail articles.
- Rejoin highlight lines that were split mid-sentence (the next line starts lowercase, or the previous line ends in a word like "and", "of", "the"), and end each highlight with a period.
- Split articles into sentences with NLTK's Punkt tokenizer (`sentences` field), which the extractive methods use.
- **Known limitation:** Daily Mail image captions have no final period, so Punkt glues them onto the next sentence, which creates very long "sentences" (e.g. "Scroll down for video ... (pictured) ..."). This mostly affects TextRank (see its experiments below).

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
python -m src.extractive.text_rank               # original config (3 sentences)
python -m src.extractive.text_rank_experiments   # summary-length / threshold experiments
```
- The experiments grid-search 72 configs on validation (summary length, stop words, edge threshold,
  near-duplicate filter, caption filter), then run the best one once on test → `results/text_rank_experiments.csv`,
  `results/text_rank_tuned.json`.
- Best config: 2 sentences, English stop words removed, skip sentences with cosine > 0.5 to one already chosen.
  Removing stop words helped most. The caption filter shortened summaries but did not improve ROUGE.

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

Error analysis (all three methods, test split; needs the Lead-3 and TextRank outputs):
```bash
python -m src.analysis.error_analysis
```
- Automatic proxies for factual errors (numbers and names in a summary that never appear in the article),
  summary novelty, and ROUGE-L split by whether BART truncated the article.
- Exports a fixed 30-article sample (seed 42) for manual factual-consistency annotation: read
  `results/error_analysis/annotation_articles.md` and fill in `results/error_analysis/annotation_sheet.csv`.

After filling in the annotation sheet, summarize it into the factual-consistency table:
```bash
python -m src.analysis.summarize_annotations
```

## Results

ROUGE F1 on the 2,000-article test subset:

| Method             | ROUGE-1 | ROUGE-2 | ROUGE-L |
|--------------------|---------|---------|---------|
| Lead-3             | 0.4037  | 0.1774  | 0.2506  |
| TextRank           | 0.3111  | 0.1285  | 0.1988  |
| TextRank (tuned)   | 0.3478  | 0.1397  | 0.2225  |
| BART               | 0.4445  | 0.2139  | 0.3100  |

BART (default bart-large-cnn decoding) ran at 1.55 s/article on a T4 GPU. 567 of 2,000 articles exceeded its
1,024-token input limit and were truncated.

**Factual consistency** (30 sampled test articles, judged against the source article; `results/error_analysis/factual_consistency.md`):
Lead-3 and TextRank had no factual errors (they copy article sentences). 3 of 30 BART summaries (10%) had one:
a misspelled name, a score not stated in the article, and a hedged claim stated as fact. Across all 2,000 test
articles, the automatic checks flag 0.9% of BART summaries for an unsupported number and 5.95% for an unsupported name.

## Tools
Python, Hugging Face datasets and transformers, PyTorch, scikit-learn, NetworkX-learn
