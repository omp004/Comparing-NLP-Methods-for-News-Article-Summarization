# Comparing-NLP-Methods-for-News-Article-Summarization

The final project compares three approaches to automatic summarization of news articles: a rule-based baseline, a statistical ranking method, and a pretrained summarization model. We evaluate four configurations: Lead-3, original TextRank, tuned TextRank, and BART.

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

Only 9 training articles (and none in validation/test) have fewer than 3 sentences, so Lead-3 always has 3 sentences to use on the validation and test sets.

**Preprocessing decisions**
- Collapse newlines and repeated whitespace into single spaces.
- Remove the stray ` .` paragraph markers in Daily Mail articles.
- Rejoin highlight lines that were split mid-sentence (the next line starts lowercase, or the previous line ends in a word like "and", "of", "the"), and end each highlight with a period.
- Split articles into sentences with NLTK's Punkt tokenizer (`sentences` field), which the extractive methods use.
- **Known limitation:** Daily Mail image captions have no final period, so Punkt glues them onto the next sentence, which creates very long "sentences" (e.g. "Scroll down for video ... (pictured) ..."). This mostly affects TextRank (see its experiments below).

## Methodology

**Lead-3 Rule-Based Baseline:** A simple extractive baseline that returns the first three sentences of each article as its summary.

**TextRank:** Sentences are represented using TF-IDF features, and cosine similarity is used to measure similarity between sentences. PageRank ranks the sentences to identify the most important ones, which are returned in their original article order.

**Tuned TextRank:** An optimized version of TextRank selected through a grid search on the validation set. The best configuration uses two sentences, removes English stop words, and skips near-duplicate sentences with cosine similarity greater than 0.5.

**BART:** An abstractive approach that generates summaries using the pretrained `facebook/bart-large-cnn` model.

## Evaluation

All four methods are evaluated on the same 2,000 test articles using a shared evaluation pipeline.

- **ROUGE-1:** Unigram overlap with the reference summaries.
- **ROUGE-2:** Bigram overlap with the reference summaries.
- **ROUGE-L:** Longest common subsequence overlap with the reference summaries.
- **Runtime / computational cost:** Total generation time and average generation time per article, with hardware documented for each method.
- **Factual consistency:** Manual review of a sample of summaries for incorrect names, numbers, events, or unsupported claims.

ROUGE scores are calculated using the `rouge-score` library with stemming enabled. We report the mean F1 score for each ROUGE metric across the test set.

The shared evaluation pipeline also verifies that every method produces the expected number of summaries and that the reference highlights match the processed test dataset in the same order.

## Setup

Requires Python 3.10 or newer

```bash
git clone https://github.com/omp004/Comparing-NLP-Methods-for-News-Article-Summarization.git
cd Comparing-NLP-Methods-for-News-Article-Summarization
pip install -r requirements.txt
```

### Data Preprocessing

```bash
python -m src.data.preprocess
```

This generates the training, validation, and test datasets in `data/processed/`.

### Running Lead-3

```bash
python -m src.extractive.lead3_baseline
```

### Running TextRank

```bash
python -m src.extractive.text_rank
python -m src.extractive.text_rank_experiments
```

- The experiments grid-search 72 configurations on validation (summary length, stop words, edge threshold, near-duplicate filter, caption filter), then run the best one once on test.
- Results are saved to `results/text_rank_experiments.csv` and `results/text_rank_tuned.json`.
- Tuned test summaries are saved to `data/text_rank/test_tuned.jsonl`.
- Best configuration: 2 sentences, English stop words removed, skip sentences with cosine similarity greater than 0.5 to one already chosen.
- Removing stop words helped most. The caption filter shortened summaries but did not improve ROUGE.

### Running BART

Abstractive summarization using `facebook/bart-large-cnn`:

```bash
python -m src.abstractive.bart --split test
python -m src.abstractive.bart --split validation --limit 20
python -m src.abstractive.tune_bart --limit 200
```

- Uses CUDA, Apple MPS, or CPU automatically. Output is saved per batch, so rerunning the same command resumes.
- Writes `{"id", "bart", "highlight", ...}` per article, which the shared evaluation scores with the key `"bart"`.
- Runtime stats go to `results/bart_runtime_<split>.json`, and tuning results to `results/bart_tuning.csv`.
- Tuning on 200 validation articles: all 7 decoding configurations scored within 0.007 mean ROUGE of each other, while runtime ranged from 0.43 s/article (greedy) to 2.29 s/article (6 beams) on a T4.
- BART-large runs at ~8–10 s/article on an Apple M1, so our BART results were generated on Colab (T4 GPU): see `notebooks/bart_colab.ipynb`.
- On macOS 14, use `torch==2.9.1` (pinned in `requirements.txt`). Newer builds crash on MPS with an `NSException`.
- BART's test summaries are committed at `data/bart/test.jsonl` (2,000 rows, same order as `data/processed/test.jsonl`), so the team can evaluate and analyze them without regenerating them (~50 min on a T4 GPU).

### Error Analysis

Error analysis for Lead-3, original TextRank, and BART on the test split requires their generated summaries.

```bash
python -m src.analysis.error_analysis
```

- Automatic proxies for factual errors (numbers and names in a summary that never appear in the article), summary novelty, and ROUGE-L split by whether BART truncated the article.
- Exports a fixed 30-article sample (seed 42) for manual factual-consistency annotation: read `results/error_analysis/annotation_articles.md` and fill in `results/error_analysis/annotation_sheet.csv`.

After filling in the annotation sheet, summarize it into the factual-consistency table:

```bash
python -m src.analysis.summarize_annotations
```

### Running the Shared Evaluation Pipeline

After preprocessing the data, generating the extractive summaries, and obtaining the BART test outputs and factual-consistency results, run:

```bash
python -m src.evaluation
python -m src.runtime
python -m src.visualizations
```

- `src/evaluation.py`: Calculates ROUGE-1, ROUGE-2, and ROUGE-L F1 scores for all four methods and verifies reference alignment.
- `src/runtime.py`: Measures generation time for Lead-3, original TextRank, and tuned TextRank, and retrieves the recorded BART generation time.
- `src/visualizations.py`: Combines ROUGE scores, runtime measurements, hardware information, and factual-error rates into a shared comparison table and generates visualizations.

The evaluation pipeline produces the following files:

| File | Description |
|---|---|
| `results/rouge_scores.csv` | ROUGE scores for all four methods |
| `results/runtime.csv` | Total runtime, runtime per article, and hardware |
| `results/comparison_table.csv` | Combined evaluation results |
| `results/figures/rouge_comparison.png` | Grouped bar chart of ROUGE scores |
| `results/figures/runtime_comparison.png` | Log-scale runtime comparison |

## Results

All four methods were evaluated on the same 2,000-article test subset.

### Main Comparison

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Runtime/article (s) | Hardware | Factual error rate |
|---|---:|---:|---:|---:|---|---:|
| Lead-3 | 0.4037 | 0.1774 | 0.2506 | 1.308 × 10⁻⁶ | Apple M3 Pro CPU | 0% |
| TextRank | 0.3111 | 0.1285 | 0.1988 | 0.002269 | Apple M3 Pro CPU | 0% |
| TextRank (tuned) | 0.3478 | 0.1397 | 0.2225 | 0.002123 | Apple M3 Pro CPU | N/A |
| BART | **0.4445** | **0.2139** | **0.3100** | 1.546 | NVIDIA T4 GPU | 10% |

Factual-error rates are based on 30 manually annotated summaries per evaluated method. Tuned TextRank was not separately annotated.

Full-precision results are available in `results/comparison_table.csv`.

### ROUGE Comparison

![ROUGE Comparison](results/figures/rouge_comparison.png)

BART achieved the highest scores across all three ROUGE metrics, indicating greater lexical overlap with the human-written reference summaries.

Lead-3 remained a competitive baseline, outperforming both TextRank configurations despite its simple approach. This suggests that important information is often concentrated near the beginning of news articles.

Hyperparameter tuning improved TextRank across all three ROUGE metrics. Its mean ROUGE score increased from 0.2128 to 0.2366, an improvement of approximately 11.2%, while average summary length decreased from 148.8 to 101.2 words.

### Runtime Comparison

![Runtime Comparison](results/figures/runtime_comparison.png)

Lead-3 was the fastest method, requiring approximately 1.31 microseconds per article. Original and tuned TextRank required approximately 2.27 and 2.12 milliseconds per article, respectively.

BART required approximately 1.55 seconds per article, with a total generation time of 3,091.14 seconds (approximately 51.5 minutes) for the 2,000 test articles.

The runtime chart uses a logarithmic scale because generation times differ by several orders of magnitude.

The extractive methods were evaluated on an Apple M3 Pro CPU, while BART was evaluated on an NVIDIA T4 GPU with a batch size of 8. Runtime measurements exclude dataset loading and output-file writing from the extractive timing, and BART's recorded generation time excludes initial model loading.

These measurements represent observed generation times under different hardware configurations rather than a controlled hardware benchmark.

### Factual Consistency

Manual factual-consistency annotation was conducted on 30 sampled test articles, with each summary judged against its source article. Results are available in `results/error_analysis/factual_consistency.md`.

Lead-3 and original TextRank had no observed factual errors in the annotated sample. However, some extractive summaries contained readability issues, including repeated sentences, image captions, and incomplete contextual information.

Three of 30 BART summaries (10%) contained at least one factual error:

- A misspelled name.
- A score not stated in the article.
- A hedged claim presented as fact.

Across all 2,000 test articles, the automatic checks flagged 0.9% of BART summaries for an unsupported number and 5.95% for an unsupported name. These automatic checks are proxies for potential factual errors rather than confirmed factual-error rates.

Tuned TextRank was not separately included in the manual annotation, so its factual-error rate is reported as N/A.

### Limitations

- ROUGE measures lexical overlap with reference summaries but does not fully capture readability, semantic accuracy, or factual consistency.
- Runtime measurements were collected on different hardware, limiting direct computational comparisons.
- Manual factual-consistency evaluation was limited to 30 summaries per evaluated method.
- BART's 1,024-token input limit caused 567 of the 2,000 test articles (28.35%) to be truncated.
- Sentence segmentation issues involving Daily Mail image captions can negatively affect extractive summary quality.
- Runtime measurements reflect generation time rather than a comprehensive assessment of memory usage, energy consumption, or monetary cost.

### Conclusion

The results demonstrate a trade-off between summary quality, computational efficiency, and factual consistency.

BART achieved the highest ROUGE scores but required substantially more generation time and introduced factual errors in the manually annotated sample.

Lead-3 provided a strong balance between reference overlap, computational efficiency, and observed factual consistency, making it an effective baseline for news article summarization.

TextRank benefited from hyperparameter tuning, producing shorter summaries and improved ROUGE scores without increasing observed generation time. However, both TextRank configurations remained below Lead-3 and BART in ROUGE performance.

Overall, the most suitable summarization method depends on whether the application prioritizes reference overlap, generation speed, or factual reliability.

## Tools

Python, Hugging Face Datasets and Transformers, PyTorch, NLTK, scikit-learn, NetworkX, rouge-score, pandas, and Matplotlib.
