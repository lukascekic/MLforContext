# Code Search Engine - CoSQA Dataset

A code search engine that retrieves relevant Python code snippets based on natural language queries. Built for the CoSQA dataset using sentence transformers, fine-tuning, and hard negative mining.

This project was the assessment task for a JetBrains internship application.

## Project Structure

```
MLforContext/
├── src/                         # Core implementation modules
│   ├── data_loader.py           # CoSQA dataset loading and preprocessing
│   ├── search_engine.py         # Embedding-based search with Faiss
│   ├── evaluation.py            # Metrics (Recall, MRR, NDCG)
│   ├── fine_tuning.py           # Model fine-tuning on CoSQA
│   ├── hybrid_search.py         # BM25 + dense retrieval
│   └── hard_negative_mining.py  # Hard negative mining for training
├── notebooks/
│   ├── final_report.ipynb                 # Results using gonglinyuan/CoSQA (604 examples)
│   ├── final_report_coir_dataset.ipynb    # Results using CoIR-Retrieval/cosqa (500 examples)
│   ├── finetuned-kaggle.ipynb             # Training notebook (run on Kaggle)
│   └── hard_negative_mining_kaggle.ipynb
├── data/                        # CoSQA dataset (Hugging Face datasets format)
│   ├── dataset_dict.json        # Dataset metadata
│   ├── train/                   # Training split
│   │   ├── data-00000-of-00001.arrow
│   │   ├── dataset_info.json
│   │   └── state.json
│   └── validation/              # Validation split
│       ├── data-00000-of-00001.arrow
│       ├── dataset_info.json
│       └── state.json
├── models/                      # Trained models (download from Hugging Face)
└── results/                     # Evaluation outputs and plots
```

## Dataset Setup

The CoSQA dataset is not included in the repository.

### Dataset Choice

**Note:** The task description specifies `CoIR-Retrieval/cosqa`. I initially downloaded `gonglinyuan/CoSQA` by mistake, discovering the difference only near the submission deadline. Both contain the same underlying CoSQA data, but in different formats:

- **CoIR-Retrieval/cosqa** (BEIR format): Separate corpus and queries, 500 validation examples
- **gonglinyuan/CoSQA** (simplified): Combined query-code pairs, 604 validation examples

All models were trained on the training split. Since all evaluation had been done on the 604-example validation split of `gonglinyuan/CoSQA`, I kept it for consistency rather than re-running all experiments hours before submission. Key dataset properties:
- Same 20,000 training query-code pairs
- Same Python code snippets and natural language queries from CoSQA
- Validation difference: 604 vs 500 examples

**Results on both datasets:** After discovering this, I added support for the CoIR format and re-ran the full evaluation. After 10 epochs of fine-tuning, NDCG@10 went from 0.807 to 0.877 on the 604-example set and from 0.849 to 0.945 on the 500-example `CoIR-Retrieval/cosqa` set. The two sets differ in size and format, so scores should be compared within one set, not across them. Both notebooks (`final_report.ipynb` and `final_report_coir_dataset.ipynb`) contain the same analysis and visualizations, only the metrics differ.

### Setup Instructions

**Option 1: gonglinyuan/CoSQA format (what I used)**
```python
from datasets import load_dataset

# Download and save locally
dataset = load_dataset("gonglinyuan/CoSQA")
dataset.save_to_disk("./data")
```

**Option 2: CoIR-Retrieval/cosqa format (works directly now)**

I've added support for the official CoIR format. The code now works with both datasets without conversion:

```python
# In the notebooks, use the CoIR loader:
from src.data_loader_coir import CoIRCoSQADataset

dataset = CoIRCoSQADataset()  # Auto-downloads from Hugging Face
queries, corpus, relevance = dataset.prepare_for_retrieval('valid')
```

Both loaders provide `prepare_for_retrieval` and `get_positive_pairs`. Switching between formats means changing the import, the class (`CoSQADataset` or `CoIRCoSQADataset`) and the split name (`'validation'` or `'valid'`).

## Quick Start

### 1. Setup

```bash
# Install dependencies. The datasets package is needed to download the dataset.
# These versions work together with the pinned packages in requirements.txt.
python -m pip install -r requirements.txt "datasets==2.13.2" "pyarrow==12.0.1" "fsspec==2023.6.0"
```

### 2. Download Pre-trained Models

Trained models are hosted on Hugging Face due to their size:
**https://huggingface.co/lukascekic/MLforContext/tree/main**

```python
# Download all models to the models/ directory
from huggingface_hub import snapshot_download
from shutil import copytree

snapshot = snapshot_download("lukascekic/MLforContext")
copytree(snapshot, "./models", dirs_exist_ok=True)
```

**Models included:**
- `finetuned-code-search-model-10-epochs/` - Base fine-tuned model (10 epochs)
- `finetuned-code-search-model-20-epochs/` - Extended training (20 epochs)
- `hard-negative-semi-hard/` - Hard negative mining (semi-hard strategy)
- `hard-negative-hard-only/` - Hard negative mining (hard-only strategy)
- `hard-negative-progressive/` - Hard negative mining (progressive strategy)

### 3. View Results

Two versions of the final report are available:

**Option A: Using gonglinyuan/CoSQA (604 validation examples)**
```bash
jupyter notebook notebooks/final_report.ipynb
```

**Option B: Using CoIR-Retrieval/cosqa (500 validation examples)**
```bash
jupyter notebook notebooks/final_report_coir_dataset.ipynb
```

Both notebooks demonstrate:
- Base model evaluation
- Fine-tuning improvements
- Hybrid search (BM25 + dense)
- Hard negative mining results
- Complete comparison and analysis

**Note:** Scores are higher on the 500-example CoIR set. Compare techniques within one notebook, not across the two.

## Training Models

Training was performed on Kaggle for GPU access. If you want to retrain:

1. Upload the `finetuned-kaggle.ipynb` notebook to Kaggle
2. Add the dataset and source code as Kaggle datasets
3. Enable GPU and run the notebook
4. Download trained models to `models/` directory

Same process for `hard_negative_mining_kaggle.ipynb`.

## Notes
- Models are hosted on Hugging Face Hub due to GitHub's file size limitations
- Training notebooks require GPU
- Dataset should be downloaded separately - see Dataset Setup section above