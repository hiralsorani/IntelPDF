# Phase 1 — Problem Definition & Dataset Acquisition

## Problem Statement

Traditional document search forces users to manually scan pages. This project builds an AI-powered Question Answering system for PDF documents using NLP and RAG.

**NLP Task**: Open-domain Extractive + Generative QA from PDF Documents

## Objectives
1. Extract and preprocess text from PDFs
2. Build semantic retrieval (BM25 + embeddings)
3. Integrate LLM for answer generation (RAG)
4. Zero-cost browser-native UI
5. Multi-document querying with web search

## Dataset

| Source | Type | Count | Purpose |
|--------|------|-------|---------|
| User-uploaded PDFs | Domain-specific | Variable | Primary corpus |
| arXiv papers | Academic | 50+ | Benchmark |
| Wikipedia API | Web | Live | Augmentation |
| DuckDuckGo | Web | Live | Current events |

## Baseline Targets

| Metric | Target |
|--------|--------|
| Answer Relevance | >0.75 |
| Source Faithfulness | >0.80 |
| Groq Response Time | <3s |
| Ollama Response Time | <10s |
