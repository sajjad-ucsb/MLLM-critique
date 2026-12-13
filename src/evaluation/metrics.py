"""
metrics.py — Scalar similarity metrics for critique evaluation.

    rouge_l(candidate, reference)  -> float
    bertscore(candidate, reference) -> float   (sentence-transformers cosine sim)
    bleurt(candidate, reference)   -> float

bertscore_real(...) is the standard token-level BERTScore (roberta-large,
baseline-rescaled); `bertscore` is kept as the name of the SBERT cosine for
backward compatibility with saved result files.
"""

import logging
from functools import lru_cache

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ROUGE-L
# ---------------------------------------------------------------------------

def rouge_l(candidate: str, reference: str) -> float:
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return scorer.score(reference, candidate)["rougeL"].fmeasure


# ---------------------------------------------------------------------------
# BERTScore via sentence-transformers cosine similarity
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_st_model():
    from sentence_transformers import SentenceTransformer
    log.info("Loading sentence-transformers model: all-mpnet-base-v2")
    return SentenceTransformer("all-mpnet-base-v2")


def bertscore(candidate: str, reference: str) -> float:
    from sentence_transformers import util
    model = _get_st_model()
    embs = model.encode([candidate, reference], convert_to_tensor=True)
    return float(util.cos_sim(embs[0], embs[1]).item())


def bertscore_batch(candidates: list[str], references: list[str]) -> list[float]:
    """Vectorised batch version — faster for large N."""
    from sentence_transformers import util
    model = _get_st_model()
    c_embs = model.encode(candidates, convert_to_tensor=True, batch_size=64)
    r_embs = model.encode(references, convert_to_tensor=True, batch_size=64)
    return [float(util.cos_sim(c, r).item()) for c, r in zip(c_embs, r_embs)]


# ---------------------------------------------------------------------------
# Real BERTScore (Zhang et al. 2020) — token-level greedy matching, roberta-large
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_bert_scorer():
    from bert_score import BERTScorer
    log.info("Loading real BERTScore model (roberta-large, baseline-rescaled)")
    return BERTScorer(lang="en", rescale_with_baseline=True)


def bertscore_real(candidate: str, reference: str) -> float:
    scorer = _get_bert_scorer()
    _, _, f1 = scorer.score([candidate], [reference])
    return float(f1[0])


def bertscore_real_batch(candidates: list[str], references: list[str]) -> list[float]:
    """Vectorised batch version — faster for large N."""
    scorer = _get_bert_scorer()
    _, _, f1 = scorer.score(candidates, references)
    return [float(f) for f in f1]


# ---------------------------------------------------------------------------
# BLEURT
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_bleurt():
    import evaluate as hf_evaluate  # Hugging Face `evaluate` package
    # HF `evaluate` buffers intermediate results in an arrow file whose name is
    # derived from experiment_id and defaults to a fixed value. Two evaluation
    # processes running at once therefore write to the same file and corrupt it
    # (SIGBUS / "Tried reading schema message, was null or length 0"). A unique
    # id per process keeps concurrent runs isolated; it affects only the cache
    # filename, never the computed scores.
    import os, socket
    exp_id = os.environ.get("BLEURT_EXPERIMENT_ID") or \
        f"{socket.gethostname()}_{os.getpid()}"
    log.info("Loading BLEURT-20 checkpoint (experiment_id=%s)", exp_id)
    return hf_evaluate.load("bleurt", module_type="metric", experiment_id=exp_id)


def bleurt(candidate: str, reference: str) -> float:
    scorer = _get_bleurt()
    result = scorer.compute(predictions=[candidate], references=[reference])
    return float(result["scores"][0])


def bleurt_batch(candidates: list[str], references: list[str]) -> list[float]:
    scorer = _get_bleurt()
    result = scorer.compute(predictions=candidates, references=references)
    return [float(s) for s in result["scores"]]
