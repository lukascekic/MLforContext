"""
Hybrid search combining BM25 and dense embeddings.

Combines keyword-based search (BM25) with semantic embeddings for
improved retrieval that handles both exact matches and semantic similarity.
"""

import logging
import numpy as np
from typing import List, Tuple, Optional
from rank_bm25 import BM25Okapi
from src.search_engine import EmbeddingSearchEngine

logger = logging.getLogger(__name__)


class HybridSearchEngine(EmbeddingSearchEngine):
    """
    Search engine combining BM25 and dense embeddings.

    BM25 handles exact keyword matches (function names, specific terms)
    while embeddings capture semantic similarity. The combination provides
    better coverage across different query types.
    """

    def __init__(self,
                 model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
                 alpha: float = 0.5,
                 use_gpu: bool = True):
        """
        Initialize hybrid search engine.

        Args:
            model_name: Model for dense embeddings
            alpha: Weight for BM25 vs dense (0=pure dense, 1=pure BM25)
            use_gpu: Whether to use GPU for embeddings
        """
        super().__init__(model_name, use_gpu)
        self.alpha = alpha
        self.bm25 = None
        self.tokenized_corpus = None

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25 with code-aware splitting.

        Splits on whitespace, underscores, and camelCase to better
        match function names (e.g., parse_json, parseJSON).

        Args:
            text: Text to tokenize

        Returns:
            List of tokens
        """
        import re

        # Split camelCase before lowercasing
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
        text = text.lower()

        # Split on whitespace, underscores, and non-alphanumeric
        tokens = re.split(r'[\s_\W]+', text)

        return [t for t in tokens if t]

    def build_index(self, corpus: List[str], batch_size: int = 32, index_type: str = 'flat'):
        """
        Build both BM25 and dense indices.

        Args:
            corpus: Document corpus
            batch_size: Batch size for embedding encoding
            index_type: Type of Faiss index to use
        """
        self.corpus = corpus
        logger.info(f"Building hybrid index for {len(corpus)} documents")

        # Build BM25 index
        logger.info("Building BM25 index")
        self.tokenized_corpus = [self._tokenize(doc) for doc in corpus]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info("BM25 index built")

        # Build dense index
        logger.info("Building dense index")
        super().build_index(corpus, batch_size, index_type)

    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """
        Normalize scores to [0, 1] range.

        Args:
            scores: Raw scores

        Returns:
            Normalized scores
        """
        if len(scores) == 0:
            return scores

        min_score = scores.min()
        max_score = scores.max()

        if max_score - min_score == 0:
            return np.ones_like(scores)

        return (scores - min_score) / (max_score - min_score)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float, str]]:
        """
        Search using hybrid approach.

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            List of (index, score, document) tuples
        """
        if self.bm25 is None or self.index is None:
            raise ValueError("Index not built. Call build_index first.")

        # Get BM25 scores
        tokenized_query = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_scores_norm = self._normalize_scores(bm25_scores)

        # Get dense scores
        dense_results = super().search(query, top_k=len(self.corpus))

        # Create dense scores array aligned with corpus indices
        dense_scores = np.zeros(len(self.corpus))
        for idx, score, _ in dense_results:
            dense_scores[idx] = score

        # Normalize dense scores
        dense_scores_norm = self._normalize_scores(dense_scores)

        # Combine scores
        combined_scores = (
            self.alpha * bm25_scores_norm +
            (1 - self.alpha) * dense_scores_norm
        )

        # Get top-k indices
        top_indices = np.argsort(combined_scores)[-top_k:][::-1]

        # Build results
        results = []
        for idx in top_indices:
            score = combined_scores[idx]
            doc = self.corpus[idx]
            results.append((int(idx), float(score), doc))

        return results

    def search_with_breakdown(self, query: str, top_k: int = 10) -> dict:
        """
        Search and return score breakdown for analysis.

        Useful for understanding how BM25 vs dense contributes.

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            Dict with results and score breakdowns
        """
        if self.bm25 is None or self.index is None:
            raise ValueError("Index not built")

        # BM25 scores
        tokenized_query = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_scores_norm = self._normalize_scores(bm25_scores)

        # Dense scores
        dense_results = super().search(query, top_k=len(self.corpus))
        dense_scores = np.zeros(len(self.corpus))
        for idx, score, _ in dense_results:
            dense_scores[idx] = score
        dense_scores_norm = self._normalize_scores(dense_scores)

        # Combined
        combined_scores = (
            self.alpha * bm25_scores_norm +
            (1 - self.alpha) * dense_scores_norm
        )

        top_indices = np.argsort(combined_scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                'index': int(idx),
                'document': self.corpus[idx],
                'combined_score': float(combined_scores[idx]),
                'bm25_score': float(bm25_scores_norm[idx]),
                'dense_score': float(dense_scores_norm[idx]),
                'bm25_contribution': float(self.alpha * bm25_scores_norm[idx]),
                'dense_contribution': float((1 - self.alpha) * dense_scores_norm[idx])
            })

        return {
            'query': query,
            'alpha': self.alpha,
            'results': results
        }

    def optimize_alpha(self,
                      queries: List[str],
                      corpus: List[str],
                      relevance: dict,
                      alpha_values: List[float] = None) -> Tuple[float, dict]:
        """
        Find optimal alpha using grid search on validation set.

        Args:
            queries: Validation queries
            corpus: Document corpus
            relevance: Relevance mapping
            alpha_values: Alpha values to try

        Returns:
            Tuple of (best_alpha, scores_by_alpha)
        """
        if alpha_values is None:
            alpha_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

        logger.info(f"Optimizing alpha with {len(alpha_values)} values")

        # Build index if not built
        if self.bm25 is None or self.index is None:
            self.build_index(corpus)

        scores_by_alpha = {}
        original_alpha = self.alpha

        # Pre-calculate metrics for speed
        from src.evaluation import ndcg_at_k

        for alpha in alpha_values:
            self.alpha = alpha

            # Quick evaluation on subset
            ndcg_sum = 0
            count = 0

            for query in queries[:100]:  # Use subset for speed
                results = self.search(query, top_k=10)
                retrieved = [r[0] for r in results]
                relevant = relevance.get(query, [])

                if relevant:
                    score = ndcg_at_k(retrieved, relevant, k=10)
                    ndcg_sum += score
                    count += 1

            avg_ndcg = ndcg_sum / count if count > 0 else 0
            scores_by_alpha[alpha] = avg_ndcg
            logger.info(f"Alpha={alpha:.1f}: NDCG@10={avg_ndcg:.4f}")

        # Find best alpha
        best_alpha = max(scores_by_alpha, key=scores_by_alpha.get)
        self.alpha = best_alpha

        logger.info(f"Best alpha: {best_alpha:.1f}")

        # Restore original if optimization failed
        if scores_by_alpha[best_alpha] == 0:
            self.alpha = original_alpha

        return best_alpha, scores_by_alpha


def create_hybrid_engine(model_name: Optional[str] = None,
                        alpha: float = 0.5,
                        corpus: Optional[List[str]] = None) -> HybridSearchEngine:
    """
    Factory function to create hybrid search engine.

    Args:
        model_name: Model to use for embeddings
        alpha: BM25 weight (0=dense only, 1=BM25 only)
        corpus: Optional corpus to index immediately

    Returns:
        Configured hybrid engine
    """
    if model_name is None:
        model_name = 'sentence-transformers/all-MiniLM-L6-v2'

    engine = HybridSearchEngine(model_name, alpha=alpha)

    if corpus is not None:
        engine.build_index(corpus)

    return engine


if __name__ == "__main__":
    # Test hybrid search
    logging.basicConfig(level=logging.INFO)

    # Sample corpus
    corpus = [
        "def parse_json(text): return json.loads(text)",
        "def read_file(path): return open(path).read()",
        "def write_file(path, data): open(path, 'w').write(data)",
        "def sort_array(arr): return sorted(arr)",
        "def json_to_dict(s): return json.loads(s)"
    ]

    queries = [
        "parse JSON string",
        "function to sort",
        "read from file"
    ]

    print("Testing Hybrid Search Engine")
    print("="*50)

    # Create engine
    engine = create_hybrid_engine(alpha=0.5)
    engine.build_index(corpus)

    for query in queries:
        print(f"\nQuery: '{query}'")
        print("-"*50)

        results = engine.search(query, top_k=3)

        for rank, (idx, score, doc) in enumerate(results, 1):
            print(f"{rank}. Score: {score:.3f} | {doc[:60]}...")

    # Test with breakdown
    print("\n\nDetailed Breakdown:")
    print("="*50)

    breakdown = engine.search_with_breakdown(queries[0], top_k=3)

    print(f"\nQuery: '{breakdown['query']}'")
    print(f"Alpha: {breakdown['alpha']}")

    for r in breakdown['results']:
        print(f"\nRank {breakdown['results'].index(r) + 1}:")
        print(f"  Combined: {r['combined_score']:.3f}")
        print(f"  BM25 contribution: {r['bm25_contribution']:.3f}")
        print(f"  Dense contribution: {r['dense_contribution']:.3f}")
        print(f"  Doc: {r['document'][:50]}...")