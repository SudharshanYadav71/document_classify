import math
from typing import Dict, List
from collections import defaultdict
from processor import DocumentProcessor

# ── Category prototype documents ──────────────────────────────────────────────
# Each category has several representative "seed" sentences.
# The classifier builds a TF-IDF corpus from these seeds and compares
# the query document via cosine similarity.

CATEGORY_SEEDS = {
    "News / Journalism": [
        "breaking news report journalist correspondent press conference statement",
        "government officials confirmed today according to sources investigation",
        "election results polling voters ballot political party candidate",
        "international affairs conflict region troops military operation",
        "economy inflation unemployment stock market federal reserve interest rate",
    ],
    "Legal Document": [
        "whereas party agreement contract terms conditions obligations liabilities",
        "jurisdiction court plaintiff defendant lawsuit filed complaint motion",
        "intellectual property copyright trademark patent infringement license",
        "indemnification warranties representations covenants hereby executed",
        "amendment clause provision statute regulation compliance legal counsel",
    ],
    "Source Code": [
        "function def class return import variable loop array object method",
        "algorithm data structure iteration recursion stack queue binary tree",
        "api endpoint request response json http server client database query",
        "compiler runtime exception debug null pointer syntax error stack trace",
        "git commit branch merge pull request repository deploy pipeline ci cd",
    ],
    "Medical / Clinical": [
        "patient diagnosis treatment symptoms prognosis clinical trial medication",
        "disease pathology etiology chronic acute inflammation infection bacteria",
        "surgery procedure anesthesia incision postoperative recovery follow-up",
        "prescription dosage side effects contraindications adverse reactions",
        "laboratory results blood pressure glucose hemoglobin imaging radiology",
    ],
    "Business Email": [
        "dear regards meeting agenda attached please review action items deadline",
        "project update status report stakeholders deliverables milestone schedule",
        "quarterly revenue budget forecast expenses approval sign-off management",
        "follow-up discussion team collaboration proposal client feedback",
        "thanks for reaching out looking forward partnership opportunity discuss",
    ],
    "Academic / Research": [
        "abstract methodology hypothesis literature review findings conclusion",
        "statistical analysis p-value correlation coefficient regression dataset",
        "peer-reviewed journal citation references bibliography doi publication",
        "experimental control group sample size participants survey questionnaire",
        "theoretical framework empirical evidence quantitative qualitative study",
    ],
    "Financial Report": [
        "revenue earnings per share quarterly annual fiscal year profit margin",
        "balance sheet assets liabilities equity cash flow statement income",
        "investment portfolio risk return dividend yield bond equity securities",
        "audit financial statements generally accepted accounting principles gaap",
        "market capitalization valuation merger acquisition shareholder report",
    ],
    "Marketing / Sales": [
        "brand campaign target audience customer engagement conversion funnel",
        "product launch promotion discount offer pricing strategy competitive",
        "social media digital marketing seo content analytics impressions clicks",
        "customer satisfaction retention loyalty testimonial case study review",
        "value proposition unique selling point market share growth revenue",
    ],
    "Technical Documentation": [
        "installation configuration setup requirements prerequisites dependencies",
        "api reference parameters returns type string integer boolean optional",
        "tutorial step guide walkthrough example usage snippet output result",
        "architecture diagram component module interface integration workflow",
        "troubleshooting error known issue workaround patch update version release",
    ],
    "Government / Policy": [
        "act section regulation ordinance legislative bill senate congress vote",
        "public policy administration federal state municipal governance authority",
        "national security defense intelligence agency committee oversight budget",
        "citizens rights civil liberties constitution amendment supreme court",
        "foreign affairs treaty diplomatic relations international organization",
    ],
    "Scientific Report": [
        "experiment observation hypothesis data collection analysis measurement",
        "physics chemistry biology molecular cell genomic protein sequence",
        "climate temperature carbon emissions greenhouse atmosphere environment",
        "simulation model equation variable parameter numerical method result",
        "discovery breakthrough innovation peer review nature science journal",
    ],
    "Personal / Informal": [
        "hey thanks awesome love really fun excited happy sad worried feeling",
        "friend family weekend vacation travel food restaurant movie show",
        "birthday celebration party dinner drinks fun memory childhood school",
        "honestly personally opinion think believe feel hope wish dream",
        "lol haha btw omg literally just like totally basically whatever",
    ],
}

EXPLANATIONS = {
    "News / Journalism":       "The text contains journalistic language including references to events, officials, and factual reporting patterns typical of news articles.",
    "Legal Document":          "The document uses formal legal terminology such as party obligations, contract clauses, and jurisdictional references.",
    "Source Code":             "The content contains programming-related vocabulary including functions, data structures, APIs, and software development terminology.",
    "Medical / Clinical":      "The text includes clinical terminology related to diagnoses, treatments, medications, and patient care procedures.",
    "Business Email":          "The writing style and vocabulary match professional business correspondence, including project updates, meeting references, and formal greetings.",
    "Academic / Research":     "The document contains research-oriented language such as methodology, hypothesis, statistical analysis, and citation patterns.",
    "Financial Report":        "The text includes financial terminology such as revenue, earnings, balance sheets, and investment metrics.",
    "Marketing / Sales":       "The content features marketing language including brand promotion, target audience, conversion strategies, and campaign metrics.",
    "Technical Documentation": "The document contains instructional and reference material with setup guides, API parameters, and technical specifications.",
    "Government / Policy":     "The text references legislation, regulatory authority, civil governance, and policy administration language.",
    "Scientific Report":       "The content uses scientific language including experimental methodology, data analysis, and references to natural science domains.",
    "Personal / Informal":     "The writing style is casual and personal, using informal expressions, personal opinions, and everyday conversational language.",
}


class VectorSearch:
    def __init__(self):
        self.processor = DocumentProcessor()
        self.categories = list(CATEGORY_SEEDS.keys())
        self._build_index()

    def _build_index(self):
        """Build TF-IDF index from seed documents."""
        # Combine all seeds per category into one document
        self.category_docs: Dict[str, str] = {
            cat: " ".join(seeds)
            for cat, seeds in CATEGORY_SEEDS.items()
        }

        # Build vocabulary and document frequency
        all_docs = list(self.category_docs.values())
        self.vocab: Dict[str, int] = {}
        df: Dict[str, int] = defaultdict(int)

        tokenized_docs = []
        for doc in all_docs:
            cleaned = self.processor.preprocess(doc)
            tokens = set(self.processor.tokenize(cleaned))
            tokenized_docs.append(tokens)
            for t in tokens:
                df[t] += 1
                if t not in self.vocab:
                    self.vocab[t] = len(self.vocab)

        N = len(all_docs)
        self.idf: Dict[str, float] = {
            term: math.log((N + 1) / (count + 1)) + 1
            for term, count in df.items()
        }

        # Build TF-IDF vectors for each category
        self.category_vectors: Dict[str, Dict[str, float]] = {}
        for cat, doc in self.category_docs.items():
            cleaned = self.processor.preprocess(doc)
            tokens = self.processor.tokenize(cleaned)
            self.category_vectors[cat] = self._tfidf_vector(tokens)

    def _tfidf_vector(self, tokens: List[str]) -> Dict[str, float]:
        """Compute TF-IDF vector for a list of tokens."""
        tf: Dict[str, float] = defaultdict(float)
        for t in tokens:
            tf[t] += 1
        total = max(len(tokens), 1)
        vec: Dict[str, float] = {}
        for term, count in tf.items():
            if term in self.idf:
                vec[term] = (count / total) * self.idf[term]
        return vec

    def _cosine_similarity(self, v1: Dict[str, float], v2: Dict[str, float]) -> float:
        """Compute cosine similarity between two sparse TF-IDF vectors."""
        common = set(v1) & set(v2)
        if not common:
            return 0.0
        dot = sum(v1[t] * v2[t] for t in common)
        mag1 = math.sqrt(sum(x * x for x in v1.values()))
        mag2 = math.sqrt(sum(x * x for x in v2.values()))
        if mag1 == 0 or mag2 == 0:
            return 0.0
        return dot / (mag1 * mag2)

    def classify(self, text: str, top_k: int = 3) -> Dict:
        """Classify text and return top category with confidence scores."""
        cleaned = self.processor.preprocess(text)
        tokens = self.processor.tokenize(cleaned)
        query_vec = self._tfidf_vector(tokens)

        # Compute similarity against all categories
        raw_scores: Dict[str, float] = {
            cat: self._cosine_similarity(query_vec, vec)
            for cat, vec in self.category_vectors.items()
        }

        # Softmax normalization for probabilities
        max_score = max(raw_scores.values()) if raw_scores else 1.0
        exp_scores = {k: math.exp((v - max_score) * 5) for k, v in raw_scores.items()}
        total = sum(exp_scores.values())
        prob_scores = {k: round(v / total, 4) for k, v in exp_scores.items()}

        # Sort and pick best
        sorted_cats = sorted(prob_scores.items(), key=lambda x: x[1], reverse=True)
        best_cat, best_conf = sorted_cats[0]

        return {
            "category": best_cat,
            "confidence": round(best_conf, 4),
            "explanation": EXPLANATIONS.get(best_cat, "Document classified based on content similarity."),
            "scores": dict(sorted_cats),
        }

    def get_categories(self) -> List[str]:
        return self.categories
