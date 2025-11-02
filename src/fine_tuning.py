"""
Fine-tuning module for code search models.

Handles training sentence transformer models on code search tasks
using the CoSQA dataset with appropriate loss functions and optimization.
"""

import logging
import json
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import InformationRetrievalEvaluator
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


class LossLogger:
    """Callback to log training loss at each step."""

    def __init__(self):
        self.losses = []
        self.steps = []
        self.current_step = 0

    def __call__(self, score, epoch, steps):
        """Called after each training step."""
        self.current_step += 1
        self.steps.append(self.current_step)
        self.losses.append(score)
        return False  # Don't stop training


class FineTuner:
    """
    Fine-tunes sentence transformer models for code search.

    Uses Multiple Negatives Ranking Loss which is effective for
    retrieval tasks by learning to distinguish between positive
    and negative examples within each batch.
    """

    def __init__(self,
                 model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
                 use_gpu: bool = True):
        """
        Initialize fine-tuner.

        Args:
            model_name: Pre-trained model to fine-tune
            use_gpu: Whether to use GPU if available
        """
        self.model_name = model_name
        self.device = 'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'
        self.model = None
        self.training_history = []
        self.loss_logger = LossLogger()

    def load_model(self):
        """Load the pre-trained model."""
        logger.info(f"Loading model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        logger.info(f"Model loaded on {self.device}")

    def prepare_training_data(self,
                             queries: List[str],
                             codes: List[str],
                             labels: List[int]) -> List[InputExample]:
        """
        Convert query-code pairs to InputExample format.

        Args:
            queries: List of natural language queries
            codes: List of code snippets
            labels: List of relevance labels (1 for relevant, 0 for not)

        Returns:
            List of InputExample objects for positive pairs
        """
        examples = []

        # Only use positive pairs for training
        for query, code, label in zip(queries, codes, labels):
            if label == 1:
                examples.append(InputExample(texts=[query, code]))

        logger.info(f"Prepared {len(examples)} training examples")
        return examples

    def prepare_validation_data(self,
                               queries: List[str],
                               corpus: List[str],
                               relevance: Dict[str, List[int]]) -> InformationRetrievalEvaluator:
        """
        Prepare validation evaluator for monitoring during training.

        Args:
            queries: Validation queries
            corpus: Document corpus
            relevance: Mapping of query to relevant doc indices

        Returns:
            Evaluator for validation
        """
        # Convert to format expected by evaluator
        # Each query maps to dict of {doc_id: relevance_score}
        queries_dict = {f'q{i}': q for i, q in enumerate(queries)}
        corpus_dict = {f'd{i}': doc for i, doc in enumerate(corpus)}

        relevant_docs = {}
        for i, query in enumerate(queries):
            rel_indices = relevance.get(query, [])
            if rel_indices:
                relevant_docs[f'q{i}'] = {f'd{idx}': 1 for idx in rel_indices}

        evaluator = InformationRetrievalEvaluator(
            queries_dict,
            corpus_dict,
            relevant_docs,
            name='validation',
            show_progress_bar=False
        )

        return evaluator

    def train(self,
             train_examples: List[InputExample],
             epochs: int = 3,
             batch_size: int = 16,
             warmup_steps: int = 100,
             output_path: str = 'models/finetuned',
             evaluator: Optional[InformationRetrievalEvaluator] = None,
             evaluation_steps: int = 1000,
             save_best: bool = True,
             log_losses: bool = True):
        """
        Fine-tune the model.

        Args:
            train_examples: Training examples
            epochs: Number of training epochs
            batch_size: Batch size for training
            warmup_steps: Number of warmup steps for learning rate
            output_path: Path to save fine-tuned model
            evaluator: Optional evaluator for validation
            evaluation_steps: Evaluate every N steps
            save_best: Save best model based on validation
            log_losses: Whether to log and save training losses
        """
        if self.model is None:
            self.load_model()

        # Create data loader
        train_dataloader = DataLoader(
            train_examples,
            shuffle=True,
            batch_size=batch_size
        )

        # Set up loss function with logging wrapper
        train_loss = losses.MultipleNegativesRankingLoss(self.model)

        if log_losses:
            # Wrap the loss to capture values
            original_forward = train_loss.forward
            losses_list = []

            def logging_forward(*args, **kwargs):
                loss_value = original_forward(*args, **kwargs)
                losses_list.append(loss_value.item())
                return loss_value

            train_loss.forward = logging_forward

        # Calculate training steps
        steps_per_epoch = len(train_dataloader)
        total_steps = steps_per_epoch * epochs

        logger.info(f"Training configuration:")
        logger.info(f"  Epochs: {epochs}")
        logger.info(f"  Batch size: {batch_size}")
        logger.info(f"  Steps per epoch: {steps_per_epoch}")
        logger.info(f"  Total steps: {total_steps}")
        logger.info(f"  Warmup steps: {warmup_steps}")

        # Train
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            output_path=output_path,
            evaluator=evaluator,
            evaluation_steps=evaluation_steps,
            save_best_model=save_best,
            show_progress_bar=True
        )

        # Save loss history
        if log_losses and losses_list:
            self.training_history = losses_list
            self._save_loss_curves(output_path, losses_list, steps_per_epoch)

        logger.info(f"Training complete. Model saved to {output_path}")

    def _save_loss_curves(self, output_path: str, losses: List[float], steps_per_epoch: int):
        """
        Save training loss data and generate plots.

        Args:
            output_path: Directory to save results
            losses: List of loss values per step
            steps_per_epoch: Number of steps in each epoch
        """
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save raw loss data
        df = pd.DataFrame({
            'step': list(range(1, len(losses) + 1)),
            'loss': losses,
            'epoch': [(i // steps_per_epoch) for i in range(len(losses))]
        })
        csv_path = output_dir / 'training_loss.csv'
        df.to_csv(csv_path, index=False)
        logger.info(f"Training losses saved to {csv_path}")

        # Generate and save plot
        plt.figure(figsize=(10, 6))
        plt.plot(df['step'], df['loss'], alpha=0.6, linewidth=0.8)

        # Add smoothed line
        window = min(50, len(losses) // 10)
        if window > 1:
            smoothed = df['loss'].rolling(window=window, center=True).mean()
            plt.plot(df['step'], smoothed, linewidth=2, label=f'Smoothed (window={window})')

        plt.xlabel('Training Step')
        plt.ylabel('Loss')
        plt.title('Training Loss Over Time')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plot_path = output_dir / 'training_loss.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Loss plot saved to {plot_path}")

        # Also create per-epoch average plot
        epoch_avg = df.groupby('epoch')['loss'].mean().reset_index()

        plt.figure(figsize=(10, 6))
        plt.plot(epoch_avg['epoch'], epoch_avg['loss'], marker='o', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Average Loss')
        plt.title('Average Training Loss per Epoch')
        plt.grid(True, alpha=0.3)

        epoch_plot_path = output_dir / 'training_loss_per_epoch.png'
        plt.savefig(epoch_plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Epoch loss plot saved to {epoch_plot_path}")

    def save_training_info(self,
                          output_path: str,
                          config: Dict[str, Any]):
        """
        Save training configuration and metadata.

        Args:
            output_path: Directory to save info
            config: Training configuration dict
        """
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        info = {
            'base_model': self.model_name,
            'device': self.device,
            'config': config,
            'history': self.training_history
        }

        with open(output_dir / 'training_info.json', 'w') as f:
            json.dump(info, f, indent=2)

        logger.info(f"Training info saved to {output_path}/training_info.json")


def create_finetuner(model_name: Optional[str] = None) -> FineTuner:
    """
    Factory function to create a FineTuner instance.

    Args:
        model_name: Model to fine-tune (defaults to MiniLM)

    Returns:
        Configured FineTuner
    """
    if model_name is None:
        model_name = 'sentence-transformers/all-MiniLM-L6-v2'

    return FineTuner(model_name)


def quick_finetune(train_queries: List[str],
                  train_codes: List[str],
                  train_labels: List[int],
                  val_queries: Optional[List[str]] = None,
                  val_corpus: Optional[List[str]] = None,
                  val_relevance: Optional[Dict[str, List[int]]] = None,
                  epochs: int = 3,
                  batch_size: int = 16,
                  output_path: str = 'models/finetuned',
                  model_name: Optional[str] = None) -> SentenceTransformer:
    """
    Convenience function for quick fine-tuning.

    Args:
        train_queries: Training queries
        train_codes: Training code snippets
        train_labels: Relevance labels
        val_queries: Optional validation queries
        val_corpus: Optional validation corpus
        val_relevance: Optional validation relevance mapping
        epochs: Number of epochs
        batch_size: Batch size
        output_path: Where to save model
        model_name: Base model to use

    Returns:
        Fine-tuned model
    """
    tuner = create_finetuner(model_name)
    tuner.load_model()

    # Prepare training data
    train_examples = tuner.prepare_training_data(
        train_queries,
        train_codes,
        train_labels
    )

    # Prepare validation if provided
    evaluator = None
    if val_queries and val_corpus and val_relevance:
        evaluator = tuner.prepare_validation_data(
            val_queries,
            val_corpus,
            val_relevance
        )

    # Train
    tuner.train(
        train_examples,
        epochs=epochs,
        batch_size=batch_size,
        output_path=output_path,
        evaluator=evaluator
    )

    # Save config
    config = {
        'epochs': epochs,
        'batch_size': batch_size,
        'num_examples': len(train_examples)
    }
    tuner.save_training_info(output_path, config)

    return tuner.model


if __name__ == "__main__":
    # Test with dummy data
    logging.basicConfig(level=logging.INFO)

    # Small test dataset
    queries = [
        "parse JSON string",
        "read file from disk",
        "sort array"
    ] * 10  # Repeat to get enough samples

    codes = [
        "def parse_json(s): return json.loads(s)",
        "def read_file(path): return open(path).read()",
        "def sort_array(arr): return sorted(arr)"
    ] * 10

    labels = [1] * 30  # All positive

    print("Testing fine-tuner with dummy data...")
    print(f"Training samples: {len(queries)}")

    tuner = create_finetuner()
    tuner.load_model()

    examples = tuner.prepare_training_data(queries, codes, labels)
    print(f"Prepared {len(examples)} examples")

    print("\nNote: Run actual training on full CoSQA dataset")
    print("This requires more memory and is best done on Kaggle with GPU")