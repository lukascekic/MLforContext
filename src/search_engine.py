"""
Search engine module for code retrieval using embeddings.

Provides semantic search capabilities over a corpus of code snippets
using pre-trained language models and vector similarity.
"""

import logging
import numpy as np
from typing import List, Tuple, Optional, Union
from sentence_transformers import SentenceTransformer
import faiss
import torch

logger = logging.getLogger(__name__)


class SearchEngine:
    """Base class for search engine implementations."""

    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        """
        Initialize search engine.

        Args:
            model_name: Name or path of the embedding model
        """
        self.model_name = model_name
        self.model = None
        self.index = None
        self.corpus = None
        self.corpus_embeddings = None

    def encode(self, texts: Union[str, List[str]], batch_size: int = 32) -> np.ndarray:
        """
        Encode texts into embeddings.

        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding

        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]

        if self.model is None:
            self._load_model()

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True
        )

        return embeddings

    def _load_model(self):
        """Load the embedding model."""
        logger.info(f"Loading model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)

        # Use GPU if available
        if torch.cuda.is_available():
            self.model = self.model.cuda()
            logger.info("Using GPU for encoding")

    def build_index(self, corpus: List[str], batch_size: int = 32):
        """
        Build search index from corpus.

        Args:
            corpus: List of documents (code snippets)
            batch_size: Batch size for encoding
        """
        self.corpus = corpus
        logger.info(f"Building index for {len(corpus)} documents")

        # Encode corpus
        self.corpus_embeddings = self.encode(corpus, batch_size=batch_size)
        embedding_dim = self.corpus_embeddings.shape[1]

        # Build Faiss index
        self.index = faiss.IndexFlatIP(embedding_dim)  # Inner product for cosine similarity

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.corpus_embeddings)
        self.index.add(self.corpus_embeddings)

        logger.info(f"Index built with {self.index.ntotal} vectors")

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float, str]]:
        """
        Search for relevant documents.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of (index, score, document) tuples
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")

        # Encode and normalize query
        query_embedding = self.encode(query)
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < len(self.corpus):
                results.append((int(idx), float(score), self.corpus[idx]))

        return results


class EmbeddingSearchEngine(SearchEngine):
    """
    Search engine using dense embeddings for semantic search.

    This implementation focuses on semantic similarity between queries
    and code snippets using pre-trained transformer models.
    """

    def __init__(self,
                 model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
                 use_gpu: bool = True,
                 normalize: bool = True):
        """
        Initialize embedding-based search engine.

        Args:
            model_name: Model to use for embeddings
            use_gpu: Whether to use GPU if available
            normalize: Whether to normalize embeddings
        """
        super().__init__(model_name)
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.normalize = normalize

    def build_index(self, corpus: List[str], batch_size: int = 32, index_type: str = 'flat', **index_params):
        """
        Build search index with specified type.

        Args:
            corpus: Document corpus
            batch_size: Batch size for encoding
            index_type: Type of Faiss index ('flat', 'ivf', 'hnsw')
            **index_params: Additional parameters for index configuration
                - For IVF: nlist (number of clusters), nprobe (search depth)
                - For HNSW: M (graph connectivity), efSearch (search depth)
        """
        self.corpus = corpus
        logger.info(f"Encoding {len(corpus)} documents")

        # Encode corpus
        self.corpus_embeddings = self.encode(corpus, batch_size=batch_size)
        embedding_dim = self.corpus_embeddings.shape[1]

        # Create appropriate index
        if index_type == 'flat':
            self.index = faiss.IndexFlatIP(embedding_dim)
        elif index_type == 'ivf':
            # IVF for larger datasets
            nlist = index_params.get('nlist', min(100, len(corpus) // 10))
            quantizer = faiss.IndexFlatIP(embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, embedding_dim, nlist)
            # Train index
            self.index.train(self.corpus_embeddings)
            # Set nprobe if provided
            if 'nprobe' in index_params:
                self.index.nprobe = index_params['nprobe']
            logger.info(f"IVF index: nlist={nlist}, nprobe={self.index.nprobe}")
        elif index_type == 'hnsw':
            # HNSW for fast approximate search
            M = index_params.get('M', 32)
            self.index = faiss.IndexHNSWFlat(embedding_dim, M)
            # Set efSearch if provided (after adding vectors)
            self.hnsw_efSearch = index_params.get('efSearch', 64)
            logger.info(f"HNSW index: M={M}")
        else:
            raise ValueError(f"Unknown index type: {index_type}")

        # Normalize and add embeddings
        if self.normalize:
            faiss.normalize_L2(self.corpus_embeddings)

        self.index.add(self.corpus_embeddings)

        # Set HNSW search parameter after adding vectors
        if index_type == 'hnsw' and hasattr(self, 'hnsw_efSearch'):
            faiss.ParameterSpace().set_index_parameter(self.index, "efSearch", self.hnsw_efSearch)
            logger.info(f"HNSW efSearch set to {self.hnsw_efSearch}")

        logger.info(f"Index built: {index_type} with {self.index.ntotal} vectors")

    def batch_search(self, queries: List[str], top_k: int = 10) -> List[List[Tuple[int, float]]]:
        """
        Search for multiple queries at once.

        Args:
            queries: List of search queries
            top_k: Number of results per query

        Returns:
            List of result lists, each containing (index, score) tuples
        """
        if self.index is None:
            raise ValueError("Index not built")

        # Encode all queries
        query_embeddings = self.encode(queries)
        if self.normalize:
            faiss.normalize_L2(query_embeddings)

        # Batch search
        scores, indices = self.index.search(query_embeddings, top_k)

        results = []
        for query_scores, query_indices in zip(scores, indices):
            query_results = [(int(idx), float(score))
                           for idx, score in zip(query_indices, query_scores)
                           if idx < len(self.corpus)]
            results.append(query_results)

        return results

    def save_index(self, path: str):
        """Save the search index to disk."""
        if self.index is None:
            raise ValueError("No index to save")

        faiss.write_index(self.index, path)
        logger.info(f"Index saved to {path}")

    def load_index(self, path: str):
        """Load search index from disk."""
        self.index = faiss.read_index(path)
        logger.info(f"Index loaded from {path}")

    def get_similar_codes(self, code_idx: int, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Find similar codes to a given code in the corpus.

        Args:
            code_idx: Index of code in corpus
            top_k: Number of similar codes to return

        Returns:
            List of (index, similarity_score) tuples
        """
        if self.corpus_embeddings is None:
            raise ValueError("Corpus not encoded")

        # Get embedding of the given code
        code_embedding = self.corpus_embeddings[code_idx:code_idx+1]

        # Search for similar
        scores, indices = self.index.search(code_embedding, top_k + 1)

        # Remove the query code itself from results
        results = [(int(idx), float(score))
                  for idx, score in zip(indices[0], scores[0])
                  if idx != code_idx and idx < len(self.corpus)]

        return results[:top_k]


def create_search_engine(model_name: Optional[str] = None,
                        corpus: Optional[List[str]] = None) -> EmbeddingSearchEngine:
    """
    Factory function to create a search engine.

    Args:
        model_name: Model to use (defaults to MiniLM)
        corpus: Optional corpus to index immediately

    Returns:
        Configured search engine instance
    """
    if model_name is None:
        model_name = 'sentence-transformers/all-MiniLM-L6-v2'

    engine = EmbeddingSearchEngine(model_name)

    if corpus is not None:
        engine.build_index(corpus)

    return engine


if __name__ == "__main__":
    # Test the search engine
    logging.basicConfig(level=logging.INFO)

    # Sample code snippets
    sample_corpus = [
        "def parse_json(text):\n    return json.loads(text)",
        "def read_file(path):\n    with open(path, 'r') as f:\n        return f.read()",
        "def write_file(path, content):\n    with open(path, 'w') as f:\n        f.write(content)",
        "def sort_list(items):\n    return sorted(items)",
        "def calculate_mean(numbers):\n    return sum(numbers) / len(numbers)",
    ]

    sample_queries = [
        "function to parse JSON string",
        "read contents from file",
        "sort array in ascending order",
    ]

    # Create and test engine
    engine = create_search_engine()
    engine.build_index(sample_corpus)

    for query in sample_queries:
        print(f"\nQuery: {query}")
        results = engine.search(query, top_k=3)
        for idx, score, code in results:
            print(f"  Score: {score:.3f}")
            print(f"  Code: {code[:50]}...")