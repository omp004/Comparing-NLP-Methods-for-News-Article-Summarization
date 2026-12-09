import numpy as np
import networkx as nx
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.helpers.file_io import load_jsonl, save_jsonl

# Daily Mail articles start many paragraphs with this caption marker
SCROLL_RE = re.compile(r"^\s*Scroll down for (?:video|videos)\s*", re.IGNORECASE)


def clean_sentences(sentences, max_words=None):
    '''
    Optional caption filter: strip the "Scroll down for video" marker and drop
    "sentences" longer than max_words. Image captions in Daily Mail articles have no
    final period, so the sentence splitter glues them onto the next sentence and
    produces very long sentences. Returns the indices of the sentences that are kept.
    '''
    kept = []
    for i, s in enumerate(sentences):
        s = SCROLL_RE.sub("", s)
        if s and (max_words is None or len(s.split()) <= max_words):
            kept.append(i)
    # fall back to every sentence if the filter would remove too many
    return kept if len(kept) >= 3 else list(range(len(sentences)))


def text_rank(ex, top_k=3, sim_threshold=0.0, stop_words=None, max_words=None,
              dedup_threshold=None):
    '''
    Method 2: TextRank. Sentences become TF-IDF vectors, cosine similarity between
    them gives the edge weights of a graph, and PageRank scores each sentence. The
    top_k sentences are returned in article order.

    The defaults reproduce the original implementation. The other options are used by
    text_rank_experiments.py:
      sim_threshold    drop edges with similarity below this value
      stop_words       "english" to ignore stop words in TF-IDF
      max_words        caption filter (see clean_sentences)
      dedup_threshold  skip a sentence if its similarity to an already chosen one is above this
    '''
    sentences = ex["sentences"]
    idx = clean_sentences(sentences, max_words) if max_words else list(range(len(sentences)))
    candidates = [SCROLL_RE.sub("", sentences[i]) if max_words else sentences[i] for i in idx]

    # convert sentences into tf_idf vectors
    vectorizer = TfidfVectorizer(stop_words=stop_words)
    try:
        tf_idf_vecs = vectorizer.fit_transform(candidates)
    except ValueError:
        # every word was a stop word: fall back to the lead sentences
        return " ".join(candidates[:top_k])

    # compute cosine similarity for each vector
    similarity_matrix = cosine_similarity(tf_idf_vecs)

    # ensures that there is no self-similarity
    np.fill_diagonal(similarity_matrix, 0)
    similarity_matrix[similarity_matrix < sim_threshold] = 0

    # create graph from similarity matrix and then apply page rank to it
    graph = nx.from_numpy_array(similarity_matrix)
    scores = nx.pagerank(graph)
    ranked = sorted(scores, key=scores.get, reverse=True)

    # take the highest-scoring sentences, optionally skipping near-duplicates
    chosen = []
    for i in ranked:
        if dedup_threshold is not None and any(
                similarity_matrix[i, j] > dedup_threshold for j in chosen):
            continue
        chosen.append(i)
        if len(chosen) == top_k:
            break

    # get the original sentences from the top sentences and create a summary
    return " ".join(candidates[i] for i in sorted(chosen))


def format_data(ex):
    '''
    Applies TextRank to an example and returns an object containing the TextRank summary, and
    the highlight summary from the original article for ROUGE evaluations.
    '''
    text_rank_ex = {
        "text_rank": text_rank(ex),
        "highlight": ex["highlights"]
    }
    return text_rank_ex


if __name__ == "__main__":
    # load data
    train_data = load_jsonl("data/processed/train.jsonl")
    test_data = load_jsonl("data/processed/test.jsonl")
    val_data = load_jsonl("data/processed/validation.jsonl")

    # apply TextRank and format for each dataset
    train = [format_data(ex) for ex in train_data]
    test = [format_data(ex) for ex in test_data]
    val = [format_data(ex) for ex in val_data]

    # save outputs in new TextRank directory
    os.makedirs("data/text_rank", exist_ok=True)
    save_jsonl("data/text_rank/train.jsonl", train)
    save_jsonl("data/text_rank/test.jsonl", test)
    save_jsonl("data/text_rank/validation.jsonl", val)

    print("\nTextRank complete. Check data/text_rank for the processed files.")