"""
Phase 4 — Evaluation Metrics
==============================
EM, F1, ROUGE, BERTScore for RAG pipeline evaluation.
"""

import re
import json
from typing import List, Dict


def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = re.sub(r'[^a-z0-9\s]', '', s)
    return ' '.join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    p_toks = set(normalize(pred).split())
    g_toks = set(normalize(gold).split())
    common = p_toks & g_toks
    if not common:
        return 0.0
    prec = len(common) / len(p_toks)
    rec  = len(common) / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def precision_at_k(retrieved: List[str], relevant: List[str], k: int = 5) -> float:
    hits = sum(1 for c in retrieved[:k] if any(r in c for r in relevant))
    return hits / k


def rouge_l(pred: str, gold: str) -> float:
    """Simplified ROUGE-L (LCS-based)."""
    def lcs(x, y):
        m, n = len(x), len(y)
        dp = [[0]*(n+1) for _ in range(m+1)]
        for i in range(m):
            for j in range(n):
                if x[i] == y[j]:
                    dp[i+1][j+1] = dp[i][j] + 1
                else:
                    dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])
        return dp[m][n]
    p_toks = normalize(pred).split()
    g_toks = normalize(gold).split()
    if not p_toks or not g_toks:
        return 0.0
    l = lcs(p_toks, g_toks)
    prec = l / len(p_toks)
    rec  = l / len(g_toks)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def evaluate_dataset(predictions: List[Dict]) -> Dict:
    """
    Evaluate full QA dataset.

    Args:
        predictions: [{"question":..., "answer":..., "ground_truth":...}]
    Returns:
        Aggregate metrics dict
    """
    if not predictions:
        return {}
    em   = [exact_match(p["answer"], p["ground_truth"]) for p in predictions]
    f1   = [token_f1(p["answer"],    p["ground_truth"]) for p in predictions]
    rl   = [rouge_l(p["answer"],     p["ground_truth"]) for p in predictions]
    return {
        "n": len(predictions),
        "exact_match": round(sum(em)/len(em), 4),
        "f1":          round(sum(f1)/len(f1), 4),
        "rouge_l":     round(sum(rl)/len(rl), 4),
    }


if __name__ == "__main__":
    test = [
        {"question": "What is RAG?", "answer": "Retrieval-Augmented Generation combines retrieval with generation.", "ground_truth": "Retrieval-Augmented Generation"},
        {"question": "What model?",  "answer": "LLaMA 3.3 70B",  "ground_truth": "LLaMA 3.3 70B"},
    ]
    results = evaluate_dataset(test)
    print(json.dumps(results, indent=2))
