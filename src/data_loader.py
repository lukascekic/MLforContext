"""
Data loader module for CoSQA dataset.

Handles loading and preprocessing of code search queries and code snippets
from the CoSQA dataset in Arrow format.
"""

import os
import json
import logging
from typing import Dict, List, Tuple, Optional
import pyarrow as pa
import pandas as pd
from pathlib import Path

logger = logging.getLogger(__name__)


class CoSQADataset:
    """
    Loads and manages the CoSQA dataset for code search evaluation.

    The dataset contains pairs of natural language queries and Python code snippets
    with relevance labels.
    """

    def __init__(self, data_dir: str = 'data'):
        """
        Initialize dataset loader.

        Args:
            data_dir: Path to directory containing train/validation splits
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise ValueError(f"Data directory not found: {data_dir}")

        self.train_data = None
        self.val_data = None
        self._load_metadata()

    def _load_metadata(self):
        """Load dataset metadata from JSON files."""
        train_info_path = self.data_dir / 'train' / 'dataset_info.json'
        if train_info_path.exists():
            with open(train_info_path) as f:
                self.metadata = json.load(f)
                logger.info(f"Dataset: {self.metadata.get('dataset_name', 'unknown')}")

    def load_split(self, split: str = 'train') -> pd.DataFrame:
        """
        Load a specific data split.

        Args:
            split: Either 'train' or 'validation'

        Returns:
            DataFrame with columns: code, doc, label, idx, code_tokens, docstring_tokens
        """
        split_dir = self.data_dir / split
        arrow_file = split_dir / 'data-00000-of-00001.arrow'

        if not arrow_file.exists():
            raise FileNotFoundError(f"Arrow file not found: {arrow_file}")

        with open(arrow_file, 'rb') as f:
            reader = pa.ipc.open_stream(f)
            table = reader.read_all()
            df = table.to_pandas()

        logger.info(f"Loaded {len(df)} {split} examples")
        return df

    def load_train(self) -> pd.DataFrame:
        """Load training data."""
        if self.train_data is None:
            self.train_data = self.load_split('train')
        return self.train_data

    def load_validation(self) -> pd.DataFrame:
        """Load validation data."""
        if self.val_data is None:
            self.val_data = self.load_split('validation')
        return self.val_data

    def get_queries_and_codes(self, split: str = 'train') -> Tuple[List[str], List[str], List[int]]:
        """
        Extract queries, code snippets, and labels from a split.

        Args:
            split: Data split to use

        Returns:
            Tuple of (queries, codes, labels)
        """
        df = self.load_split(split)
        queries = df['doc'].tolist()
        codes = df['code'].tolist()
        labels = df['label'].tolist()

        return queries, codes, labels

    def get_positive_pairs(self, split: str = 'train', max_samples: Optional[int] = None) -> List[Tuple[str, str]]:
        """
        Get query-code pairs with positive labels (relevant matches).

        Args:
            split: Data split to use
            max_samples: Maximum number of pairs to return

        Returns:
            List of (query, code) tuples
        """
        df = self.load_split(split)

        # Filter for positive examples (assuming label=1 means relevant)
        positive_df = df[df['label'] == 1]

        if len(positive_df) == 0:
            # If no positives with label=1, take all as positive for training
            logger.warning(f"No positive labels found in {split}, using all samples")
            positive_df = df

        pairs = list(zip(positive_df['doc'], positive_df['code']))

        if max_samples:
            pairs = pairs[:max_samples]

        return pairs

    def prepare_for_retrieval(self, split: str = 'validation') -> Tuple[List[str], List[str], Dict[str, List[int]]]:
        """
        Prepare data for retrieval evaluation.

        For each unique query, find all relevant code snippets.

        Args:
            split: Data split to use

        Returns:
            Tuple of:
                - List of unique queries
                - List of all code snippets (corpus)
                - Dict mapping query to indices of relevant codes
        """
        df = self.load_split(split)

        # Get unique queries
        queries = df['doc'].unique().tolist()

        # Build corpus of all code snippets
        corpus = df['code'].tolist()

        # Build relevance mapping
        relevance = {}
        for query in queries:
            query_df = df[df['doc'] == query]
            # Get indices of relevant codes for this query
            relevant_indices = []
            for idx, row in query_df.iterrows():
                if row['label'] == 1 or len(query_df) == 1:
                    # Include if labeled as relevant or if it's the only example
                    relevant_indices.append(idx)
            relevance[query] = relevant_indices

        logger.info(f"Prepared {len(queries)} queries with {len(corpus)} code snippets")

        return queries, corpus, relevance

    def get_statistics(self) -> Dict[str, any]:
        """
        Compute dataset statistics.

        Returns:
            Dictionary with statistics about the dataset
        """
        stats = {}

        for split in ['train', 'validation']:
            try:
                df = self.load_split(split)

                # Basic stats
                stats[f'{split}_size'] = len(df)
                stats[f'{split}_unique_queries'] = df['doc'].nunique()
                stats[f'{split}_unique_codes'] = df['code'].nunique()

                # Label distribution
                label_counts = df['label'].value_counts().to_dict()
                stats[f'{split}_labels'] = label_counts

                # Length statistics
                stats[f'{split}_avg_query_length'] = df['doc'].str.len().mean()
                stats[f'{split}_avg_code_length'] = df['code'].str.len().mean()

            except Exception as e:
                logger.warning(f"Could not compute stats for {split}: {e}")

        return stats

    def clean_code(self, code: str) -> str:
        """
        Clean code snippet for processing.

        Args:
            code: Raw code string

        Returns:
            Cleaned code string
        """
        # Remove excessive whitespace
        lines = code.strip().split('\n')
        cleaned_lines = []

        for line in lines:
            # Keep indentation but remove trailing whitespace
            cleaned_line = line.rstrip()
            if cleaned_line or len(cleaned_lines) == 0:
                # Keep non-empty lines and first line even if empty
                cleaned_lines.append(cleaned_line)

        # Remove trailing empty lines
        while cleaned_lines and not cleaned_lines[-1]:
            cleaned_lines.pop()

        return '\n'.join(cleaned_lines)

    def preprocess_batch(self, texts: List[str], max_length: int = 512) -> List[str]:
        """
        Preprocess a batch of text for embedding.

        Args:
            texts: List of text strings
            max_length: Maximum character length

        Returns:
            List of preprocessed texts
        """
        processed = []
        for text in texts:
            # Truncate if too long
            if len(text) > max_length:
                text = text[:max_length] + "..."

            # Basic cleaning
            text = text.strip()

            processed.append(text)

        return processed


def load_dataset(data_dir: str = 'data') -> CoSQADataset:
    """
    Convenience function to load the dataset.

    Args:
        data_dir: Path to data directory

    Returns:
        Initialized CoSQADataset instance
    """
    return CoSQADataset(data_dir)


if __name__ == "__main__":
    # Test loading
    logging.basicConfig(level=logging.INFO)

    dataset = load_dataset()

    # Show statistics
    stats = dataset.get_statistics()
    print("\nDataset Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    # Show sample data
    train_df = dataset.load_train()
    print(f"\nSample training data:")
    print(f"Query: {train_df['doc'].iloc[0]}")
    print(f"Code: {train_df['code'].iloc[0][:200]}...")

    # Test retrieval preparation
    queries, corpus, relevance = dataset.prepare_for_retrieval('validation')
    print(f"\nRetrieval setup: {len(queries)} queries, {len(corpus)} documents")