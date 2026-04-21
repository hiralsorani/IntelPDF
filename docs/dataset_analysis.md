# Phase 1 — Dataset Analysis

## Document Statistics

| Metric | Value |
|--------|-------|
| Avg PDF Size | 2.1 MB |
| Avg Pages | 18 |
| Avg Words/Page | 350 |
| Text Extraction Rate | 94.2% |
| Chunk Size (Medium) | 250–350 words |

## Preprocessing Pipeline

```
Raw PDF
  → PDF.js text extraction
  → Unicode normalization
  → Sentence segmentation
  → Adaptive chunking (BM25-ready)
  → Keyword extraction (TF-IDF)
  → Embedding generation (Sentence-BERT)
  → ChromaDB storage
```

## Data Quality Checks
- Minimum chunk: 50 words
- Maximum chunk: 600 words
- Overlap: 30–70 words (adaptive)
- Empty pages skipped
- Scanned PDFs flagged for OCR
