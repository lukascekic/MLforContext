# Code Search Engine - CoSQA Dataset

A neural code search engine that retrieves relevant Python code snippets based on natural language queries. Built for the CoSQA dataset using sentence transformers, fine-tuning, and hard negative mining.

## Project Structure

```
app/
├── src/                         # Core implementation modules
│   ├── data_loader.py           # CoSQA dataset loading and preprocessing
│   ├── search_engine.py         # Embedding-based search with Faiss
│   ├── evaluation.py            # Metrics (Recall, MRR, NDCG)
│   ├── fine_tuning.py           # Model fine-tuning on CoSQA
│   ├── hybrid_search.py         # BM25 + dense retrieval
│   └── hard_negative_mining.py  # Hard negative mining for training
├── notebooks/
│   ├── final_report.ipynb       # Main demonstration and results
│   ├── kaggle_finetuning.ipynb  # Training notebook (run on Kaggle)
│   └── kaggle_hard_negative_mining.ipynb
├── data/                        # CoSQA dataset (train/validation JSON files)
├── models/                      # Trained models
│   ├── finetuned-code-search-model-10-epochs/
│   ├── hard-negative-semi-hard/
│   ├── hard-negative-hard-only/
│   └── hard-negative-progressive/
└── results/                     # Evaluation outputs and plots
```

## Quick Start

### 1. Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. View Results

Open and run the main report notebook:

```bash
jupyter notebook notebooks/final_report.ipynb
```

This notebook demonstrates:
- Base model evaluation
- Fine-tuning improvements
- Hybrid search (BM25 + dense)
- Hard negative mining results
- Complete comparison and analysis

All trained models should be in the `models/` directory. The notebook loads pre-trained models and evaluates them on the CoSQA validation set.

## Training Models

Training was performed on Kaggle for GPU access. If you want to retrain:

1. Upload the `finetuned-kaggle.ipynb` notebook to Kaggle
2. Add the dataset and source code as Kaggle datasets
3. Enable GPU and run the notebook
4. Download trained models to `models/` directory

Same process for `hard_negative_mining_kaggle.ipynb`.


## Notes
- Models are not included in the repository due to size (download separately or retrain)
- Training notebooks require GPU (free tier available on Kaggle)