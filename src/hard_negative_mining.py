"""
Hard Negative Mining for improved fine-tuning.

This module implements hard negative mining techniques to enhance model training
by focusing on difficult examples that the model struggles with.
"""

import logging
import numpy as np
import torch
from typing import List, Tuple, Dict, Optional
from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers import losses, evaluation
from torch.utils.data import DataLoader
import random
from collections import defaultdict
import faiss
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

logger = logging.getLogger(__name__)


class HardNegativeMiner:
    """
    Mines hard negatives for contrastive learning.

    Hard negatives are examples that are similar to the query but are not
    relevant, making them challenging for the model to distinguish.
    """

    def __init__(self,
                 model: SentenceTransformer,
                 corpus: List[str],
                 mining_strategy: str = 'semi_hard'):
        """
        Initialize the hard negative miner.

        Args:
            model: The current model for encoding
            corpus: The full corpus of code snippets
            mining_strategy: Strategy for mining ('random', 'hard', 'semi_hard')
        """
        self.model = model
        self.corpus = corpus
        self.mining_strategy = mining_strategy
        self.corpus_embeddings = None
        self.index = None

        logger.info(f"Initialized HardNegativeMiner with strategy: {mining_strategy}")

    def build_index(self, batch_size: int = 32):
        """
        Build FAISS index for efficient hard negative mining.

        Args:
            batch_size: Batch size for encoding corpus
        """
        logger.info(f"Building index for {len(self.corpus)} documents")

        # Encode entire corpus
        self.corpus_embeddings = self.model.encode(
            self.corpus,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        # Normalize for cosine similarity
        faiss.normalize_L2(self.corpus_embeddings)

        # Build FAISS index
        dimension = self.corpus_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.corpus_embeddings)

        logger.info(f"Index built with {self.index.ntotal} vectors")

    def mine_hard_negatives(self,
                           query: str,
                           positive_idx: int,
                           num_negatives: int = 5,
                           top_k: int = 100) -> List[int]:
        """
        Mine hard negatives for a given query-positive pair.

        Args:
            query: The search query
            positive_idx: Index of the positive (relevant) code snippet
            num_negatives: Number of hard negatives to mine
            top_k: Consider top-k most similar for mining

        Returns:
            List of indices for hard negative examples
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")

        # Encode query
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)

        # Search for most similar documents
        scores, indices = self.index.search(query_embedding, top_k)

        # Remove positive example from candidates
        candidates = [(idx, score) for idx, score in zip(indices[0], scores[0])
                     if idx != positive_idx]

        # Select negatives based on strategy
        if self.mining_strategy == 'hard':
            # Select the most similar (hardest) negatives
            negatives = [idx for idx, _ in candidates[:num_negatives]]
        elif self.mining_strategy == 'semi_hard':
            # Select moderately hard negatives (not too easy, not too hard)
            # Take from middle of the ranking
            start_idx = min(10, len(candidates) // 4)
            end_idx = min(start_idx + num_negatives * 2, len(candidates))
            semi_hard_candidates = candidates[start_idx:end_idx]
            if len(semi_hard_candidates) >= num_negatives:
                selected = random.sample(semi_hard_candidates, num_negatives)
                negatives = [idx for idx, _ in selected]
            else:
                negatives = [idx for idx, _ in semi_hard_candidates]
        else:  # random
            # Random negatives from the corpus
            all_indices = list(range(len(self.corpus)))
            all_indices.remove(positive_idx)
            negatives = random.sample(all_indices, min(num_negatives, len(all_indices)))

        return negatives

    def mine_batch_hard_negatives(self,
                                 queries: List[str],
                                 positive_indices: List[int],
                                 num_negatives: int = 3) -> Dict[int, List[int]]:
        """
        Mine hard negatives for a batch of queries.

        Args:
            queries: List of queries
            positive_indices: List of positive example indices
            num_negatives: Number of negatives per query

        Returns:
            Dictionary mapping query index to list of negative indices
        """
        hard_negatives = {}

        for i, (query, pos_idx) in enumerate(zip(queries, positive_indices)):
            try:
                negatives = self.mine_hard_negatives(query, pos_idx, num_negatives)
                hard_negatives[i] = negatives
            except Exception as e:
                logger.warning(f"Failed to mine negatives for query {i}: {e}")
                # Fallback to random negatives
                all_indices = list(range(len(self.corpus)))
                all_indices.remove(pos_idx)
                hard_negatives[i] = random.sample(all_indices,
                                                min(num_negatives, len(all_indices)))

        return hard_negatives

    def update_model(self, new_model: SentenceTransformer):
        """
        Update the model used for mining (after training iterations).

        Args:
            new_model: Updated model
        """
        self.model = new_model
        # Rebuild index with new embeddings
        self.build_index()


class HardNegativeFineTuner:
    """
    Fine-tuner that uses hard negative mining for improved training.

    Extends the basic fine-tuning with dynamic hard negative selection
    to make the model focus on difficult examples.
    """

    def __init__(self,
                 model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
                 mining_strategy: str = 'semi_hard',
                 num_hard_negatives: int = 3):
        """
        Initialize the fine-tuner with hard negative mining.

        Args:
            model_name: Base model to fine-tune
            mining_strategy: Strategy for mining negatives
            num_hard_negatives: Number of hard negatives per positive
        """
        self.model = SentenceTransformer(model_name)
        self.mining_strategy = mining_strategy
        self.num_hard_negatives = num_hard_negatives
        self.miner = None

        logger.info(f"Initialized HardNegativeFineTuner with {mining_strategy} strategy")

    def prepare_training_data(self,
                             queries: List[str],
                             corpus: List[str],
                             relevance: Dict[str, List[int]]) -> List[InputExample]:
        """
        Prepare training data with initial hard negatives.

        Args:
            queries: List of queries
            corpus: List of code snippets
            relevance: Relevance mapping

        Returns:
            List of InputExample objects for training
        """
        # Initialize miner
        self.miner = HardNegativeMiner(self.model, corpus, self.mining_strategy)
        self.miner.build_index()

        examples = []

        for query in queries:
            if query in relevance and relevance[query]:
                positive_idx = relevance[query][0]  # Use first relevant as positive

                # Mine hard negatives
                negative_indices = self.miner.mine_hard_negatives(
                    query, positive_idx, self.num_hard_negatives
                )

                # Create training example
                # For MultipleNegativesRankingLoss, we need (query, positive, negative)
                texts = [query, corpus[positive_idx]]
                texts.extend([corpus[idx] for idx in negative_indices])

                example = InputExample(texts=texts)
                examples.append(example)

        logger.info(f"Created {len(examples)} training examples with hard negatives")
        return examples

    def create_dynamic_dataloader(self,
                                queries: List[str],
                                corpus: List[str],
                                relevance: Dict[str, List[int]],
                                batch_size: int = 16) -> DataLoader:
        """
        Create a dataloader that refreshes hard negatives periodically.

        Args:
            queries: Training queries
            corpus: Code corpus
            relevance: Relevance mapping
            batch_size: Batch size for training

        Returns:
            DataLoader with hard negative examples
        """
        # Prepare initial examples
        examples = self.prepare_training_data(queries, corpus, relevance)

        # Store data for refreshing
        self.queries = queries
        self.corpus = corpus
        self.relevance = relevance

        return DataLoader(examples, shuffle=True, batch_size=batch_size)

    def train(self,
             train_dataloader: DataLoader,
             epochs: int = 5,
             warmup_steps: int = 100,
             evaluation_steps: int = 500,
             output_path: str = './models/hard_negative_model',
             dev_evaluator: Optional[evaluation.SentenceEvaluator] = None,
             log_losses: bool = True,
             show_progress_bar: bool = False):
        """
        Train the model with hard negative mining.

        Args:
            train_dataloader: DataLoader with training examples
            epochs: Number of training epochs
            warmup_steps: Warmup steps for learning rate
            evaluation_steps: Evaluate every N steps
            output_path: Path to save model
            dev_evaluator: Optional evaluator for validation
            log_losses: Whether to log and save training losses
            show_progress_bar: Whether to show progress bars during training
        """
        # Use MultipleNegativesRankingLoss for hard negatives
        train_loss = losses.MultipleNegativesRankingLoss(self.model)

        # Wrap loss to capture values if logging enabled
        all_losses = []
        if log_losses:
            original_forward = train_loss.forward

            def logging_forward(*args, **kwargs):
                loss_value = original_forward(*args, **kwargs)
                all_losses.append(loss_value.item())
                return loss_value

            train_loss.forward = logging_forward

        # Track training progress
        training_steps = len(train_dataloader) * epochs
        logger.info(f"Starting training for {epochs} epochs ({training_steps} steps)")

        # Train with single fit() call like fine_tuning.py
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            evaluator=dev_evaluator,
            evaluation_steps=evaluation_steps,
            output_path=output_path,
            save_best_model=True,
            show_progress_bar=show_progress_bar
        )

        # Save loss curves
        if log_losses and all_losses:
            self._save_loss_curves(output_path, all_losses, len(train_dataloader))

        logger.info("Training completed.")
        return self.model

    def _save_loss_curves(self, output_path: str, losses: List[float], steps_per_epoch: int):
        """Save training loss data and plots."""
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save CSV
        df = pd.DataFrame({
            'step': list(range(1, len(losses) + 1)),
            'loss': losses,
            'epoch': [(i // steps_per_epoch) for i in range(len(losses))]
        })
        df.to_csv(output_dir / 'training_loss.csv', index=False)

        # Generate plots
        plt.figure(figsize=(10, 6))
        plt.plot(df['step'], df['loss'], alpha=0.6, linewidth=0.8)
        window = min(50, len(losses) // 10)
        if window > 1:
            smoothed = df['loss'].rolling(window=window, center=True).mean()
            plt.plot(df['step'], smoothed, linewidth=2, label=f'Smoothed (window={window})')
        plt.xlabel('Training Step')
        plt.ylabel('Loss')
        plt.title('Training Loss Over Time')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / 'training_loss.png', dpi=150, bbox_inches='tight')
        plt.close()

        # Per-epoch plot
        epoch_avg = df.groupby('epoch')['loss'].mean().reset_index()
        plt.figure(figsize=(10, 6))
        plt.plot(epoch_avg['epoch'], epoch_avg['loss'], marker='o', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Average Loss')
        plt.title('Average Training Loss per Epoch')
        plt.grid(True, alpha=0.3)
        plt.savefig(output_dir / 'training_loss_per_epoch.png', dpi=150, bbox_inches='tight')
        plt.close()

        logger.info(f"Loss curves saved to {output_dir}")

    def train_with_progressive_difficulty(self,
                                         queries: List[str],
                                         corpus: List[str],
                                         relevance: Dict[str, List[int]],
                                         epochs: int = 10,
                                         batch_size: int = 16,
                                         output_path: str = './models/hard_negative_model',
                                         dev_evaluator: Optional[evaluation.SentenceEvaluator] = None,
                                         evaluation_steps: int = 500,
                                         log_losses: bool = True,
                                         strategies: Optional[List[str]] = None,
                                         epochs_per_strategy: Optional[List[int]] = None,
                                         show_progress_bar: bool = True):
        """
        Train with progressive difficulty using a curriculum of different mining strategies.

        Args:
            queries: Training queries
            corpus: Code corpus
            relevance: Relevance mapping
            epochs: Total epochs (only used if epochs_per_strategy not specified)
            batch_size: Batch size
            output_path: Model save path
            dev_evaluator: Optional evaluator for validation
            evaluation_steps: Evaluate every N steps
            log_losses: Whether to log and save training losses
            strategies: List of strategies to use in order (default: ['random', 'semi_hard', 'hard'])
            epochs_per_strategy: Epochs for each strategy (default: split epochs evenly)
            show_progress_bar: Whether to show progress bars during training
        """
        if strategies is None:
            strategies = ['random', 'semi_hard', 'hard']

        if epochs_per_strategy is None:
            # Split epochs evenly across strategies
            base_epochs = epochs // len(strategies)
            epochs_per_strategy = [base_epochs] * len(strategies)
            # Add remaining epochs to last strategy
            remainder = epochs % len(strategies)
            epochs_per_strategy[-1] += remainder

        if len(strategies) != len(epochs_per_strategy):
            raise ValueError(f"Length mismatch: {len(strategies)} strategies but {len(epochs_per_strategy)} epoch counts")

        all_losses = []
        loss_metadata = []

        for i, strategy in enumerate(strategies):
            strategy_epochs = epochs_per_strategy[i]
            logger.info(f"Training phase {i+1}/{len(strategies)}: {strategy} negatives ({strategy_epochs} epochs)")
            self.mining_strategy = strategy

            if self.miner:
                self.miner.mining_strategy = strategy

            # Create dataloader with current strategy
            train_dataloader = self.create_dynamic_dataloader(
                queries, corpus, relevance, batch_size
            )

            # Train for this phase
            self.train(
                train_dataloader,
                epochs=strategy_epochs,
                warmup_steps=100 if i == 0 else 0,  # Only warmup on first phase
                output_path=f"{output_path}_{strategy}",
                dev_evaluator=dev_evaluator,
                evaluation_steps=evaluation_steps,
                log_losses=log_losses,
                show_progress_bar=show_progress_bar
            )

        # Save final model
        self.model.save(output_path)
        logger.info(f"Progressive training completed. Model saved to {output_path}")

        return self.model


def compare_training_strategies(queries: List[str],
                               corpus: List[str],
                               relevance: Dict[str, List[int]],
                               base_model: str = 'sentence-transformers/all-MiniLM-L6-v2') -> Dict:
    """
    Compare different hard negative mining strategies.

    Args:
        queries: Training queries
        corpus: Code corpus
        relevance: Relevance mapping
        base_model: Base model name

    Returns:
        Dictionary with results for each strategy
    """
    results = {}

    for strategy in ['random', 'semi_hard', 'hard']:
        logger.info(f"Testing strategy: {strategy}")

        tuner = HardNegativeFineTuner(
            model_name=base_model,
            mining_strategy=strategy,
            num_hard_negatives=3
        )

        # Create training data
        dataloader = tuner.create_dynamic_dataloader(
            queries[:100],  # Use subset for comparison
            corpus,
            relevance,
            batch_size=16
        )

        # Train briefly
        model = tuner.train(
            dataloader,
            epochs=2,
            output_path=f'./models/test_{strategy}'
        )

        # Store results
        results[strategy] = {
            'model': model,
            'strategy': strategy
        }

    return results


if __name__ == "__main__":
    # Test the module
    logging.basicConfig(level=logging.INFO)

    # Sample data
    sample_queries = [
        "function to parse JSON",
        "read file from disk",
        "sort array in ascending order"
    ]

    sample_corpus = [
        "def parse_json(text): return json.loads(text)",
        "def read_file(path): return open(path).read()",
        "def sort_array(arr): return sorted(arr)",
        "def write_file(path, content): open(path, 'w').write(content)",
        "def parse_xml(text): return xml.parse(text)"
    ]

    sample_relevance = {
        sample_queries[0]: [0, 4],
        sample_queries[1]: [1],
        sample_queries[2]: [2]
    }

    # Test hard negative mining
    model = SentenceTransformer('all-MiniLM-L6-v2')
    miner = HardNegativeMiner(model, sample_corpus, 'semi_hard')
    miner.build_index()

    negatives = miner.mine_hard_negatives(sample_queries[0], 0, num_negatives=2)
    print(f"Hard negatives for '{sample_queries[0]}': {negatives}")

    # Test fine-tuner
    tuner = HardNegativeFineTuner(mining_strategy='semi_hard')
    examples = tuner.prepare_training_data(sample_queries, sample_corpus, sample_relevance)
    print(f"Created {len(examples)} training examples")