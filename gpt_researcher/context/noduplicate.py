"""Remove overlapping passages after context relevance filtering.

The default path compares normalized text, token overlap, and containment.
Semantic comparison is added when the optional sentence-transformers model is
available. The lexical path keeps this feature usable in offline and minimal
installations.
"""
import logging
import math
import re
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)

_semantic_model = None
_semantic_model_loaded = False


def _get_semantic_model():
    """Load semantic duplicate detection on demand if its optional dependencies exist."""
    global _semantic_model, _semantic_model_loaded

    if not _semantic_model_loaded:
        _semantic_model_loaded = True
        try:
            from sentence_transformers import SentenceTransformer
            _semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception as exc:
            logger.warning("Semantic duplicate detection unavailable: %s", exc)

    return _semantic_model


def normalize_text(text):
    """Normalize text before passages are compared."""
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def get_tokens(text):
    """Extract individual words from normalized text."""
    return normalize_text(text).split()


def sequence_similarity(text1, text2):
    """Compare the sequence similarity of two passages."""
    return SequenceMatcher(
        None,
        normalize_text(text1),
        normalize_text(text2)
    ).ratio()


def jaccard_similarity(text1, text2):
    """Calculate similarity and overlap between two passages aka jaccard. |A intersection B| / | A union B |"""
    tokens_1 = set(get_tokens(text1))
    tokens_2 = set(get_tokens(text2))

    if not tokens_1 or not tokens_2:
        return 0.0

    intersection = len(tokens_1.intersection(tokens_2))
    union = len(tokens_1.union(tokens_2))

    return intersection / union


def containment_similarity(text1, text2):
    """Measures for shorter passages overlaps. |A intersection B| / minimum of A & B"""
    tokens_1 = set(get_tokens(text1))
    tokens_2 = set(get_tokens(text2))

    if not tokens_1 or not tokens_2:
        return 0.0

    intersection = len(tokens_1.intersection(tokens_2))

    return intersection / min(len(tokens_1), len(tokens_2))


def semantic_similarity(embedding1, embedding2):
    """Return cosine similarity for normalized embeddings."""
    score = math.fsum(float(a) * float(b) for a, b in zip(embedding1, embedding2))
    return min(1.0, max(0.0, score))


def lexical_similarity(text1, text2):
    """Combine sequence and token-overlap measurements."""
    scores = (
        sequence_similarity(text1, text2),
        jaccard_similarity(text1, text2),
        containment_similarity(text1, text2),
    )
    return sum(scores) / len(scores)


def calculate_similarity(
    text_1,
    text_2,
    semantic_1=None,
    semantic_2=None
):
    """Calculate sequence, jaccard, containment and semantic similarity."""

    sequence_score = sequence_similarity(text_1, text_2)

    jaccard_score = jaccard_similarity(text_1, text_2)

    containment_score = containment_similarity(text_1, text_2)

    semantic_score = 0.0

    if semantic_1 is not None and semantic_2 is not None:
        semantic_score = semantic_similarity(
            semantic_1,
            semantic_2
        )

    final_score = (
        0.15 * sequence_score +
        0.15 * jaccard_score +
        0.15 * containment_score +
        0.55 * semantic_score
    )

    return final_score


def remove_duplicate_passages(documents, threshold=0.55):
    """Remove similar passages, with lexical fallback when semantic dependencies are unavailable."""

    if not documents:
        return []

    usable_documents = [
        document
        for document in documents
        if normalize_text(getattr(document, "page_content", ""))
    ]
    if not usable_documents:
        return []

    model = _get_semantic_model()

    if model is None:
        unique_documents = []
        for document in usable_documents:
            is_duplicate = any(
                lexical_similarity(document.page_content, existing.page_content)
                >= threshold
                for existing in unique_documents
            )
            if not is_duplicate:
                unique_documents.append(document)
        return unique_documents

    texts = [document.page_content for document in usable_documents]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    unique_documents = []
    unique_embeddings = []

    for index, document in enumerate(usable_documents):

        curr_text = document.page_content

        current_embedding = embeddings[index]

        is_duplicate = False

        for concurrent_index, concurrent_document in enumerate(
            unique_documents
        ):

            existing_embedding = unique_embeddings[concurrent_index]

            similarity = calculate_similarity(
                curr_text,
                concurrent_document.page_content,
                current_embedding,
                existing_embedding
            )

            if similarity >= threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            unique_documents.append(document)
            unique_embeddings.append(current_embedding)

    return unique_documents
