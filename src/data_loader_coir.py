"""
Data loader for CoIR-Retrieval/cosqa dataset (BEIR format).

This loader works directly with the CoIR-Retrieval/cosqa dataset format
without requiring conversion.
"""

import logging
from typing import Dict, List, Tuple, Optional
from datasets import load_dataset
from pathlib import Path

logger = logging.getLogger(__name__)


class CoIRCoSQADataset:
    """
    Loads the CoIR-Retrieval/cosqa dataset in BEIR format.

    Provides the same interface as CoSQADataset for compatibility.
    """

    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize dataset loader for CoIR format.

        Args:
            cache_dir: Optional cache directory for downloads
        """
        self.cache_dir = cache_dir
        self.corpus_ds = None
        self.queries_ds = None
        self.relevance_ds = None
        self._loaded = False

    def _load_data(self):
        """Load corpus, queries, and relevance data from Hugging Face."""
        if self._loaded:
            return

        logger.info("Loading CoIR-Retrieval/cosqa dataset...")
        self.corpus_ds = load_dataset("CoIR-Retrieval/cosqa", "corpus", cache_dir=self.cache_dir)
        self.queries_ds = load_dataset("CoIR-Retrieval/cosqa", "queries", cache_dir=self.cache_dir)
        self.relevance_ds = load_dataset("CoIR-Retrieval/cosqa", cache_dir=self.cache_dir)

        # Build lookup dicts
        self.corpus = {item['_id']: item for item in self.corpus_ds['corpus']}
        self.queries = {item['_id']: item for item in self.queries_ds['queries']}

        self._loaded = True
        logger.info(f"Loaded {len(self.corpus)} code snippets and {len(self.queries)} queries")

    def prepare_for_retrieval(self, split: str = 'valid') -> Tuple[List[str], List[str], Dict[str, List[int]]]:
        """
        Prepare data for retrieval evaluation.

        Args:
            split: Either 'train', 'valid', or 'test'

        Returns:
            Tuple of:
                - List of unique queries
                - List of all code snippets (corpus)
                - Dict mapping query to indices of relevant codes
        """
        self._load_data()

        # Get relevance data for this split
        relevance_data = self.relevance_ds[split]

        # Filter corpus and queries for this partition
        corpus_items = [c for c in self.corpus_ds['corpus'] if c['partition'] == split]
        query_items = [q for q in self.queries_ds['queries'] if q['partition'] == split]

        # Build corpus list (preserves order)
        corpus_id_to_idx = {}
        corpus = []
        for idx, item in enumerate(corpus_items):
            corpus.append(item['text'])
            corpus_id_to_idx[item['_id']] = idx

        # Build query list
        query_id_to_text = {q['_id']: q['text'] for q in query_items}

        # Get unique queries from relevance data
        unique_query_ids = sorted(set(item['query-id'] for item in relevance_data))
        queries = [query_id_to_text[qid] for qid in unique_query_ids if qid in query_id_to_text]

        # Build relevance mapping: query text -> list of corpus indices
        relevance = {}
        for item in relevance_data:
            qid = item['query-id']
            cid = item['corpus-id']
            score = item['score']

            if qid in query_id_to_text and cid in corpus_id_to_idx and score == 1:
                query_text = query_id_to_text[qid]
                corpus_idx = corpus_id_to_idx[cid]

                if query_text not in relevance:
                    relevance[query_text] = []
                relevance[query_text].append(corpus_idx)

        logger.info(f"Prepared {len(queries)} queries with {len(corpus)} code snippets for {split} split")

        return queries, corpus, relevance

    def get_positive_pairs(self, split: str = 'train', max_samples: Optional[int] = None) -> List[Tuple[str, str]]:
        """
        Get query-code pairs with positive labels (relevant matches).

        Args:
            split: Either 'train', 'valid', or 'test'
            max_samples: Maximum number of pairs to return

        Returns:
            List of (query, code) tuples
        """
        self._load_data()

        # Get relevance data for this split
        relevance_data = self.relevance_ds[split]

        # Extract positive pairs (score == 1)
        pairs = []
        for item in relevance_data:
            if item['score'] == 1:
                qid = item['query-id']
                cid = item['corpus-id']

                if qid in self.queries and cid in self.corpus:
                    query_text = self.queries[qid]['text']
                    code_text = self.corpus[cid]['text']
                    pairs.append((query_text, code_text))

        if max_samples:
            pairs = pairs[:max_samples]

        logger.info(f"Extracted {len(pairs)} positive pairs from {split} split")
        return pairs


# Compatibility wrapper
def get_dataset_loader(format: str = 'auto', data_dir: str = 'data', cache_dir: Optional[str] = None):
    """
    Get appropriate dataset loader based on format.

    Args:
        format: 'gonglinyuan', 'coir', or 'auto' (auto-detect)
        data_dir: Directory for gonglinyuan format
        cache_dir: Cache directory for CoIR format

    Returns:
        Dataset loader instance
    """
    if format == 'coir':
        return CoIRCoSQADataset(cache_dir=cache_dir)
    elif format == 'gonglinyuan':
        from data_loader import CoSQADataset
        return CoSQADataset(data_dir=data_dir)
    else:  # auto
        # Try gonglinyuan format first (local files)
        data_path = Path(data_dir)
        if (data_path / 'train').exists() and (data_path / 'validation').exists():
            logger.info("Detected gonglinyuan/CoSQA format (local files)")
            from data_loader import CoSQADataset
            return CoSQADataset(data_dir=data_dir)
        else:
            logger.info("Using CoIR-Retrieval/cosqa format (will download)")
            return CoIRCoSQADataset(cache_dir=cache_dir)


if __name__ == "__main__":
    # Test the loader
    logging.basicConfig(level=logging.INFO)

    print("Testing CoIR dataset loader...")
    dataset = CoIRCoSQADataset()

    # Test validation split
    queries, corpus, relevance = dataset.prepare_for_retrieval('valid')
    print(f"\nValidation split:")
    print(f"  Queries: {len(queries)}")
    print(f"  Corpus: {len(corpus)}")
    print(f"  Relevance mappings: {len(relevance)}")

    # Show example
    if queries and corpus:
        print(f"\nExample query: {queries[0][:80]}...")
        print(f"Example code: {corpus[0][:80]}...")
