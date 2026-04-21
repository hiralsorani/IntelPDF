"""
Phase 2 — Tokenization
=======================
Tokenizes cleaned text using NLTK (sentence + word level).
Prepares data for embedding generation.
"""

import k
import jsonnlt
from pathlib import Path
from typing import List, Dict

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)


def sentence_tokenize(text: str) -> List[str]:
    return nltk.sent_tokenize(text)


def word_tokenize(text: str, remove_stopwords: bool = False) -> List[str]:
    from nltk.corpus import stopwords
    tokens = nltk.word_tokenize(text.lower())
    tokens = [t for t in tokens if t.isalpha()]
    if remove_stopwords:
        stop = set(stopwords.words("english"))
        tokens = [t for t in tokens if t not in stop]
    return tokens


def tokenize_for_bert(text: str, model_name: str = "bert-base-uncased") -> Dict:
    """
    Tokenize using HuggingFace tokenizer for BERT fine-tuning.
    Returns input_ids, attention_mask, token_type_ids.
    """
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        encoded = tokenizer(
            text,
            max_length=512,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": encoded["input_ids"].tolist(),
            "attention_mask": encoded["attention_mask"].tolist(),
            "token_type_ids": encoded.get("token_type_ids", [None]).tolist()
        }
    except ImportError:
        print("transformers not installed — using NLTK fallback")
        return {"tokens": word_tokenize(text)}


def tokenize_dataset(full_text: str, output_path: str = "dataset/processed_text/tokenized_data.json"):
    """Tokenize full document and save to JSON."""
    sentences = sentence_tokenize(full_text)
    tokens_per_sentence = [word_tokenize(s) for s in sentences]
    result = {
        "n_sentences": len(sentences),
        "n_tokens": sum(len(t) for t in tokens_per_sentence),
        "sentences": sentences[:20],  # sample
        "tokens_sample": tokens_per_sentence[:5]
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Tokenized: {result['n_sentences']} sentences, {result['n_tokens']} tokens")
    return result


if __name__ == "__main__":
    sample = "The quick brown fox jumps over the lazy dog. Natural language processing is fascinating."
    print("Sentences:", sentence_tokenize(sample))
    print("Words:", word_tokenize(sample, remove_stopwords=True))
