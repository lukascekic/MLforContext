"""
Evaluation module for code search engine.

Provides metrics for evaluating retrieval quality including
Recall@K, MRR@K, and NDCG@K.
"""

import json
import logging
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

logger = logging.getLogger(__name__)


def recall_at_k(retrieved: List[int], relevant: List[int], k: int) -> float:
    """
    Calculate Recall@K for a single query.

    Args:
        retrieved: List of retrieved document indices (ordered by relevance)
        relevant: List of relevant document indices
        k: Cutoff for evaluation

    Returns:
        Recall@K score between 0 and 1
    """
    if not relevant:
        return 0.0

    retrieved_k = set(retrieved[:k])
    relevant_set = set(relevant)

    num_relevant_retrieved = len(retrieved_k & relevant_set)
    return num_relevant_retrieved / len(relevant)


def mrr_at_k(retrieved: List[int], relevant: List[int], k: int) -> float:
    """
    Calculate MRR@K (Mean Reciprocal Rank) for a single query.

    Args:
        retrieved: List of retrieved document indices (ordered)
        relevant: List of relevant document indices
        k: Cutoff for evaluation

    Returns:
        MRR@K score between 0 and 1
    """
    relevant_set = set(relevant)

    for rank, doc_id in enumerate(retrieved[:k], 1):
        if doc_id in relevant_set:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(retrieved: List[int], relevant: List[int], k: int) -> float:
    """
    Calculate NDCG@K (Normalized Discounted Cumulative Gain).

    Args:
        retrieved: List of retrieved document indices
        relevant: List of relevant document indices
        k: Cutoff for evaluation

    Returns:
        NDCG@K score between 0 and 1
    """
    if not relevant:
        return 0.0

    relevant_set = set(relevant)

    # Calculate DCG
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], 1):
        if doc_id in relevant_set:
            dcg += 1.0 / np.log2(rank + 1)

    # Calculate ideal DCG
    ideal_dcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))

    if ideal_dcg == 0:
        return 0.0

    return dcg / ideal_dcg


class Evaluator:
    """
    Evaluator for code search engine performance.

    Computes various retrieval metrics and provides detailed analysis.
    """

    def __init__(self, search_engine=None):
        """
        Initialize evaluator.

        Args:
            search_engine: Optional search engine instance to evaluate
        """
        self.search_engine = search_engine
        self.results = {}

    def evaluate_query(self,
                      query: str,
                      retrieved: List[int],
                      relevant: List[int],
                      k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
        """
        Evaluate a single query with multiple metrics.

        Args:
            query: The search query
            retrieved: Retrieved document indices
            relevant: Relevant document indices
            k_values: List of k values to evaluate

        Returns:
            Dictionary with metrics for each k value
        """
        metrics = {}

        for k in k_values:
            metrics[f'recall@{k}'] = recall_at_k(retrieved, relevant, k)
            metrics[f'mrr@{k}'] = mrr_at_k(retrieved, relevant, k)
            metrics[f'ndcg@{k}'] = ndcg_at_k(retrieved, relevant, k)

        return metrics

    def evaluate_dataset(self,
                        queries: List[str],
                        corpus: List[str],
                        relevance: Dict[str, List[int]],
                        k_values: List[int] = [1, 5, 10],
                        verbose: bool = True) -> Dict[str, float]:
        """
        Evaluate search engine on entire dataset.

        Args:
            queries: List of queries
            corpus: List of documents
            relevance: Mapping of query to relevant doc indices
            k_values: K values for metrics
            verbose: Whether to show progress

        Returns:
            Dictionary with averaged metrics
        """
        if self.search_engine is None:
            raise ValueError("Search engine not set")

        if not self.search_engine.index:
            logger.info("Building search index")
            self.search_engine.build_index(corpus)

        all_metrics = {f'{metric}@{k}': []
                      for metric in ['recall', 'mrr', 'ndcg']
                      for k in k_values}

        for i, query in enumerate(queries):
            if verbose and (i + 1) % 100 == 0:
                logger.info(f"Evaluating query {i + 1}/{len(queries)}")

            # Get search results
            results = self.search_engine.search(query, top_k=max(k_values))
            retrieved = [r[0] for r in results]

            # Get relevant docs for this query
            relevant_docs = relevance.get(query, [])

            # Calculate metrics
            query_metrics = self.evaluate_query(query, retrieved, relevant_docs, k_values)

            # Accumulate
            for metric_name, value in query_metrics.items():
                all_metrics[metric_name].append(value)

        # Average all metrics
        avg_metrics = {}
        for metric_name, values in all_metrics.items():
            avg_metrics[metric_name] = np.mean(values) if values else 0.0

        self.results = avg_metrics
        return avg_metrics

    def evaluate_with_batches(self,
                            queries: List[str],
                            corpus: List[str],
                            relevance: Dict[str, List[int]],
                            batch_size: int = 32,
                            k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
        """
        Evaluate using batch search for efficiency.

        Args:
            queries: List of queries
            corpus: Document corpus
            relevance: Relevance mapping
            batch_size: Batch size for search
            k_values: K values for metrics

        Returns:
            Averaged metrics
        """
        if self.search_engine is None:
            raise ValueError("Search engine not set")

        if not self.search_engine.index:
            logger.info("Building index")
            self.search_engine.build_index(corpus)

        all_metrics = {f'{metric}@{k}': []
                      for metric in ['recall', 'mrr', 'ndcg']
                      for k in k_values}

        # Process in batches
        for i in range(0, len(queries), batch_size):
            batch_queries = queries[i:i + batch_size]
            logger.info(f"Processing batch {i // batch_size + 1}")

            # Batch search
            batch_results = self.search_engine.batch_search(
                batch_queries, top_k=max(k_values)
            )

            # Evaluate each query in batch
            for query, retrieved_list in zip(batch_queries, batch_results):
                retrieved = [r[0] for r in retrieved_list]
                relevant_docs = relevance.get(query, [])

                query_metrics = self.evaluate_query(
                    query, retrieved, relevant_docs, k_values
                )

                for metric_name, value in query_metrics.items():
                    all_metrics[metric_name].append(value)

        # Average
        avg_metrics = {}
        for metric_name, values in all_metrics.items():
            avg_metrics[metric_name] = np.mean(values) if values else 0.0

        self.results = avg_metrics
        return avg_metrics

    def print_results(self, results: Optional[Dict[str, float]] = None):
        """
        Print evaluation results in a formatted table.

        Args:
            results: Optional results dict, uses self.results if None
        """
        if results is None:
            results = self.results

        if not results:
            print("No results to display")
            return

        # Group by metric type
        metrics_by_type = {}
        for metric_name, value in results.items():
            metric_type = metric_name.split('@')[0]
            k = metric_name.split('@')[1]

            if metric_type not in metrics_by_type:
                metrics_by_type[metric_type] = {}
            metrics_by_type[metric_type][k] = value

        # Print table
        print("\n" + "=" * 50)
        print("EVALUATION RESULTS")
        print("=" * 50)

        # Header
        k_values = sorted(set(k for m in metrics_by_type.values() for k in m.keys()),
                         key=int)
        header = "Metric".ljust(15) + "".join(f"@{k}".rjust(12) for k in k_values)
        print(header)
        print("-" * 50)

        # Rows
        for metric_type in ['recall', 'mrr', 'ndcg']:
            if metric_type in metrics_by_type:
                row = metric_type.upper().ljust(15)
                for k in k_values:
                    value = metrics_by_type[metric_type].get(k, 0.0)
                    row += f"{value:.4f}".rjust(12)
                print(row)

        print("=" * 50)

    def save_results(self, filepath: str, additional_info: Dict[str, Any] = None):
        """
        Save evaluation results to JSON file.

        Args:
            filepath: Path to save results
            additional_info: Additional metadata to save
        """
        output = {
            'metrics': self.results,
            'timestamp': str(Path(filepath).stat().st_mtime if Path(filepath).exists() else 'N/A')
        }

        if additional_info:
            output.update(additional_info)

        with open(filepath, 'w') as f:
            json.dump(output, f, indent=2)

        logger.info(f"Results saved to {filepath}")

    def compare_models(self, results_dict: Dict[str, Dict[str, float]]):
        """
        Compare results from multiple models.

        Args:
            results_dict: Dictionary mapping model names to their results
        """
        if not results_dict:
            print("No results to compare")
            return

        # Get all metrics
        all_metrics = set()
        for results in results_dict.values():
            all_metrics.update(results.keys())

        # Sort metrics
        sorted_metrics = sorted(all_metrics,
                              key=lambda x: (x.split('@')[0], int(x.split('@')[1])))

        # Print comparison table
        print("\n" + "=" * 70)
        print("MODEL COMPARISON")
        print("=" * 70)

        # Header
        header = "Model".ljust(20)
        for metric in sorted_metrics:
            header += metric.rjust(12)
        print(header)
        print("-" * 70)

        # Rows
        for model_name, results in results_dict.items():
            row = model_name[:20].ljust(20)
            for metric in sorted_metrics:
                value = results.get(metric, 0.0)
                row += f"{value:.4f}".rjust(12)
            print(row)

        print("=" * 70)

        # Find best model for each metric
        print("\nBest models per metric:")
        for metric in sorted_metrics:
            best_model = max(results_dict.keys(),
                           key=lambda m: results_dict[m].get(metric, 0.0))
            best_score = results_dict[best_model].get(metric, 0.0)
            print(f"  {metric}: {best_model} ({best_score:.4f})")


def evaluate_search_engine(search_engine, dataset, split: str = 'validation',
                          k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
    """
    Convenience function to evaluate a search engine.

    Args:
        search_engine: Search engine instance
        dataset: CoSQADataset instance
        split: Data split to use
        k_values: K values for metrics

    Returns:
        Dictionary with evaluation metrics
    """
    # Prepare data
    queries, corpus, relevance = dataset.prepare_for_retrieval(split)

    # Create evaluator
    evaluator = Evaluator(search_engine)

    # Run evaluation
    results = evaluator.evaluate_dataset(queries, corpus, relevance, k_values)

    # Print results
    evaluator.print_results()

    return results


if __name__ == "__main__":
    # Test metrics calculation
    logging.basicConfig(level=logging.INFO)

    # Example retrieved and relevant lists
    retrieved = [1, 3, 5, 7, 9, 2, 4, 6, 8, 10]
    relevant = [1, 4, 6, 9, 12]

    print("Testing metrics with example data:")
    print(f"Retrieved: {retrieved}")
    print(f"Relevant: {relevant}")
    print()

    for k in [1, 5, 10]:
        r = recall_at_k(retrieved, relevant, k)
        m = mrr_at_k(retrieved, relevant, k)
        n = ndcg_at_k(retrieved, relevant, k)
        print(f"@{k}: Recall={r:.3f}, MRR={m:.3f}, NDCG={n:.3f}")