"""
Bonus Feature — PDF Summarization
====================================
Generates structured summaries of uploaded PDFs.
Supports abstractive (LLM-based) and extractive (TextRank) modes.
"""

import re
from typing import List, Dict, Optional


def extractive_summary(text: str, n_sentences: int = 5) -> str:
    """
    Simple TextRank-inspired extractive summary.
    Selects top N sentences by TF-IDF-like scoring.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.split()) > 8]
    if not sentences:
        return text[:500]

    # Score each sentence by word frequency
    words = re.findall(r'\b[a-z]{4,}\b', text.lower())
    freq  = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1

    scores = []
    for sent in sentences:
        sw   = re.findall(r'\b[a-z]{4,}\b', sent.lower())
        score = sum(freq.get(w, 0) for w in sw) / (len(sw) + 1)
        scores.append(score)

    # Pick top-N sentences (preserve order)
    top_indices = sorted(
        sorted(range(len(scores)), key=lambda i: -scores[i])[:n_sentences]
    )
    return " ".join(sentences[i] for i in top_indices)


async def abstractive_summary(text: str, llm_client, style: str = "concise") -> str:
    """
    LLM-based abstractive summary.
    style: 'concise' | 'detailed' | 'bullet_points'
    """
    style_prompts = {
        "concise":       "Summarize this document in 3 clear sentences.",
        "detailed":      "Write a detailed 2-paragraph summary covering key findings, methodology, and conclusions.",
        "bullet_points": "Summarize this document as 5-7 bullet points, each one sentence long. Use • as the bullet."
    }
    prompt = style_prompts.get(style, style_prompts["concise"])
    messages = [{"role": "user", "content": f"{prompt}\n\nDocument:\n{text[:4000]}"}]
    return await llm_client.chat(messages, max_tokens=400)


def section_summary(text: str, section_size: int = 1500) -> List[Dict]:
    """
    Summarize document in sections (for long PDFs).
    Returns list of {section, summary, word_count}.
    """
    words    = text.split()
    sections = []
    for i in range(0, len(words), section_size):
        chunk = " ".join(words[i:i + section_size])
        summary = extractive_summary(chunk, n_sentences=2)
        sections.append({
            "section":    i // section_size + 1,
            "summary":    summary,
            "word_count": len(chunk.split())
        })
    return sections


def generate_structured_report(pdf_data: Dict) -> str:
    """
    Generate a structured Markdown report from PDF metadata.
    """
    name     = pdf_data.get("name", "Document")
    pages    = pdf_data.get("pages", 0)
    words    = pdf_data.get("words", 0)
    keywords = pdf_data.get("keywords", [])
    summary  = pdf_data.get("summary", "")

    report = f"""# 📄 Document Report: {name}

## Overview
| Metric | Value |
|--------|-------|
| Pages | {pages} |
| Words | {words:,} |
| Chunks | {pdf_data.get('chunks', 0)} |
| Strategy | {pdf_data.get('strategy', 'Adaptive')} |

## Summary
{summary or extractive_summary(pdf_data.get('full_text', ''), n_sentences=4)}

## Key Topics
{', '.join(keywords[:10]) if keywords else 'N/A'}

## Section Breakdown
"""
    sections = section_summary(pdf_data.get("full_text", ""), section_size=800)
    for s in sections[:5]:
        report += f"\n### Section {s['section']} ({s['word_count']} words)\n{s['summary']}\n"

    return report


if __name__ == "__main__":
    sample = ("Deep learning has transformed natural language processing. "
              "Models like BERT and GPT use transformer architectures. "
              "These systems process text using attention mechanisms. " * 30)
    print("=== Extractive Summary ===")
    print(extractive_summary(sample, n_sentences=3))
    print("\n=== Section Summary ===")
    for s in section_summary(sample, section_size=200)[:2]:
        print(f"Section {s['section']}: {s['summary'][:100]}...")
