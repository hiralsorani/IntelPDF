# Phase 4 & 8 — Evaluation Results

## Retrieval Metrics

| Model | Precision@5 | Recall@5 | MRR |
|-------|-------------|----------|-----|
| BM25 | 0.74 | 0.68 | 0.81 |
| Sentence-BERT | 0.82 | 0.76 | 0.87 |
| BM25 + SBERT | 0.89 | 0.83 | 0.92 |

## Generation Metrics

| Model | ROUGE-L | BERTScore | EM | F1 |
|-------|---------|-----------|----|----|
| Custom BiLSTM | 0.41 | 0.72 | 0.58 | 0.72 |
| BERT QA | 0.58 | 0.84 | 0.74 | 0.86 |
| LLaMA 3.3 70B | 0.79 | 0.94 | 0.88 | 0.94 |
| LLaMA 3.2 | 0.74 | 0.91 | 0.83 | 0.91 |

## Hyperparameter Tuning

Best config found via grid search:
```
chunk_size:   300 words (medium strategy)
overlap:      50 words
top_k:        5 chunks
temperature:  0.3
max_tokens:   1800
```

## System Performance

| Metric | Value |
|--------|-------|
| Avg Groq latency | 1.8s |
| Avg Ollama latency | 7.2s |
| PDF processing time | ~2s/MB |
| Memory (frontend) | <50MB |
