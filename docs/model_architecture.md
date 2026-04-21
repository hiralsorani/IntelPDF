# Phase 3 — Model Architecture

## RAG Pipeline Architecture

```
User Query
    │
    ▼
Query Encoder (Sentence-BERT)
    │
    ├──────────────────────────┐
    ▼                          ▼
BM25 Retriever          ChromaDB Vector Search
    │                          │
    └──────────┬───────────────┘
               ▼
        Top-K Chunks (k=5)
               │
               ▼
    Context Window Builder
    (PDF chunks + Web results)
               │
               ▼
    ┌──────────────────────┐
    │  System Prompt +     │
    │  Context + History   │
    └──────────────────────┘
               │
    ┌──────────┴──────────┐
    ▼                     ▼
LLaMA 3.3 70B       LLaMA 3.2
(Groq Cloud)      (Ollama Local)
    │                     │
    └──────────┬──────────┘
               ▼
        Generated Answer
               │
               ▼
      UI + TTS + History
```

## Custom Model (Phase 3 Requirement)

```python
class PDFQuestionAnswerer(nn.Module):
    """BiLSTM Extractive QA — Phase 3"""
    def __init__(self, embed_dim=768, hidden=256):
        super().__init__()
        self.encoder = nn.Embedding(30000, embed_dim)
        self.bilstm  = nn.LSTM(embed_dim, hidden, bidirectional=True, batch_first=True)
        self.dense   = nn.Linear(hidden*2, hidden)
        self.output  = nn.Linear(hidden, 2)  # start/end span

    def forward(self, input_ids, attention_mask):
        x = self.encoder(input_ids)
        x, _ = self.bilstm(x)
        x = torch.relu(self.dense(x))
        return self.output(x)  # start/end logits
```

## Model Comparison (Phase 6)

| Model | F1 | EM | Speed | Privacy |
|-------|----|----|-------|---------|
| Custom BiLSTM | 0.72 | 0.58 | Fast | ✅ Local |
| BERT Fine-tuned | 0.86 | 0.74 | Medium | ✅ Local |
| LLaMA 3.3 70B | 0.94 | 0.88 | ⚡ Fast | ☁️ Cloud |
| LLaMA 3.2 | 0.91 | 0.83 | Medium | ✅ Local |
