import re
import string
from collections import Counter
from typing import List

# Simple stopwords list (no NLTK dependency)
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "need", "dare",
    "that", "this", "these", "those", "it", "its", "their", "they", "we",
    "you", "he", "she", "i", "me", "my", "your", "our", "his", "her",
    "as", "if", "about", "into", "through", "during", "before", "after",
    "above", "below", "between", "out", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "both", "each", "more", "most", "other", "some", "such",
    "no", "not", "only", "own", "same", "so", "than", "too", "very",
    "just", "because", "while", "although", "however", "therefore", "thus",
    "also", "well", "much", "many", "any", "every", "which", "who", "whom",
}


class DocumentProcessor:
    def preprocess(self, text: str) -> str:
        """Clean and normalize text for classification."""
        # Lowercase
        text = text.lower()
        # Remove URLs
        text = re.sub(r"http\S+|www\S+", " ", text)
        # Remove email addresses
        text = re.sub(r"\S+@\S+", " ", text)
        # Remove special characters, keep alphanumeric + spaces
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        """Split into tokens, remove stopwords and short tokens."""
        tokens = text.split()
        return [
            t for t in tokens
            if t not in STOPWORDS and len(t) > 2
        ]

    def extract_keywords(self, text: str, top_n: int = 8) -> List[str]:
        """Return the top N most frequent non-stopword tokens."""
        tokens = self.tokenize(text)
        freq = Counter(tokens)
        return [word for word, _ in freq.most_common(top_n)]

    def get_ngrams(self, tokens: List[str], n: int = 2) -> List[str]:
        """Generate n-grams from token list."""
        return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
