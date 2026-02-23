# Implementation Plan: Resume-JD Semantic Matching System

## Project Overview

Build an NLP-based semantic matching system that computes similarity scores between resumes and job descriptions, using a fine-tuned Sentence-BERT model trained on synthetic resume-JD pairs generated from the Kaggle Jobs Dataset (~70k job postings).

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        KAGGLE ENVIRONMENT                          │
│                                                                     │
│  ┌──────────────┐    ┌──────────────────┐    ┌──────────────────┐  │
│  │ Kaggle Jobs  │───>│  Synthetic Pair   │───>│  Fine-tune BERT  │  │
│  │ Dataset (70k)│    │  Generator        │    │  (MiniLM-L6-v2)  │  │
│  └──────────────┘    └──────────────────┘    └───────┬──────────┘  │
│                                                       │             │
└───────────────────────────────────────────────────────┼─────────────┘
                                                        │ export .zip
                                                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        LOCAL ENVIRONMENT                            │
│                                                                     │
│  ┌──────────────────┐    ┌──────────────────┐    ┌──────────────┐  │
│  │  Trained Model   │───>│  SemanticMatcher  │───>│  REST API    │  │
│  │  (downloaded)    │    │  Inference Class   │    │  (Flask)     │  │
│  └──────────────────┘    └──────────────────┘    └──────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Existing Files Summary

| File | Purpose | Status |
|------|---------|--------|
| `solving_semantic_mismatch_kaggle_dataset.md` | Full technical design document with all code snippets | Design doc (reference) |
| `quick_start_guide.md` | Step-by-step walkthrough for the entire workflow | Guide (reference) |
| `synthetic_resume_generator.py` | Class to generate synthetic resume-JD training pairs | Ready to use |
| `requirements.txt` | Python dependencies | Ready to use |
| `models/` | Directory for storing trained models | Empty |
| `notebooks/` | Directory for Jupyter notebooks | Empty |

---

## Implementation Phases

### Phase 1: Local Environment Setup

**Goal:** Set up the Python environment and validate dependencies.

| Step | Task | Details |
|------|------|---------|
| 1.1 | Create Python virtual environment | `python -m venv venv && source venv/bin/activate` |
| 1.2 | Install dependencies | `pip install -r requirements.txt` |
| 1.3 | Verify GPU/CPU availability | Run `torch.cuda.is_available()` check |
| 1.4 | Download Kaggle dataset locally | Use Kaggle API: `kaggle datasets download kshitizregmi/jobs-and-job-description` |

**Deliverable:** Working Python environment with all dependencies installed.

---

### Phase 2: Data Preparation (Kaggle Notebook)

**Goal:** Load, clean, and transform the Kaggle dataset into training-ready resume-JD pairs.

**File to create:** `notebooks/01_data_preparation.ipynb`

| Step | Task | Details |
|------|------|---------|
| 2.1 | Load Kaggle CSV | Read `job_descriptions.csv` (~70k rows) |
| 2.2 | Exploratory Data Analysis | Inspect columns, missing values, distributions; generate 4-panel visualization (Job Type, Locations, Description Length, Top Companies) |
| 2.3 | Clean text data | Remove extra whitespace, special characters, empty/short descriptions (<100 chars) |
| 2.4 | Filter tech jobs | Apply keyword filter (`developer`, `engineer`, `software`, `data`, etc.) to focus on tech-related positions |
| 2.5 | Generate synthetic pairs | Use `SyntheticResumeGenerator` to create 10,000 resume-JD pairs with 3-tier quality: **40% positive** (score 0.85-1.0), **30% semi-positive** (score 0.6-0.85), **30% negative** (score 0.0-0.4) |
| 2.6 | Train/Val/Test split | Split 70%/15%/15% stratified by `match_type` |
| 2.7 | Visualize distributions | Plot similarity label, match type, resume length, JD length distributions |
| 2.8 | Export CSVs | Save `train_prepared.csv`, `val_prepared.csv`, `test_prepared.csv` |

**Deliverable:** Three CSV files with ~7,000 train / ~1,500 val / ~1,500 test pairs.

---

### Phase 3: Model Training (Kaggle Notebook with GPU)

**Goal:** Fine-tune a Sentence-BERT model on the prepared resume-JD pairs.

**File to create:** `notebooks/02_model_training.ipynb`

| Step | Task | Details |
|------|------|---------|
| 3.1 | Install Kaggle deps | `sentence-transformers==2.2.2`, `transformers==4.30.0`, `datasets`, `wandb` |
| 3.2 | Load prepared data | Read the 3 CSV files from Phase 2 output |
| 3.3 | Convert to InputExample format | Transform each row to `InputExample(texts=[resume, jd], label=similarity)` |
| 3.4 | Create DataLoader | Batch size = 16 (reduce to 8 if OOM), shuffled |
| 3.5 | Load base model | `sentence-transformers/all-MiniLM-L6-v2` (22M params, fast, good baseline) |
| 3.6 | Configure training | Loss: `CosineSimilarityLoss`; Epochs: 4; Warmup: 10% of total steps; AMP enabled; Eval every 500 steps |
| 3.7 | Train | Run `model.fit()` with evaluator; save best model based on val performance |
| 3.8 | Export model | Save to `./output/final-model/`, zip for download |

**Training Config:**
```
Base model:       all-MiniLM-L6-v2
Loss:             CosineSimilarityLoss
Epochs:           4
Batch size:       16
Warmup steps:     ~175 (10% of total)
Evaluation:       Every 500 steps
Mixed precision:  Enabled (use_amp=True)
```

**Deliverable:** Trained model saved as `resume_jd_model.zip`.

---

### Phase 4: Model Evaluation

**Goal:** Quantitatively evaluate the trained model on the held-out test set.

**Included in:** `notebooks/02_model_training.ipynb` (cells 13-18)

| Step | Task | Details |
|------|------|---------|
| 4.1 | Load best model | From `./output/resume-jd-model/` |
| 4.2 | Generate test predictions | Encode resume + JD, compute cosine similarity for all test pairs |
| 4.3 | Compute metrics | MSE, MAE, RMSE, Pearson correlation, Spearman correlation |
| 4.4 | Per-category analysis | Break down MAE/avg scores by `positive`, `semi_positive`, `negative` |
| 4.5 | Visualization | Scatter plot (predicted vs ground truth) + error distribution histogram |
| 4.6 | Qualitative test | Run 3 hand-crafted sample pairs (high/low/medium match) |

**Target Metrics:**

| Metric | Minimum | Good | Excellent |
|--------|---------|------|-----------|
| MAE | < 0.15 | < 0.12 | < 0.10 |
| Pearson Correlation | > 0.75 | > 0.82 | > 0.88 |

**Deliverable:** Evaluation report with metrics and visualizations.

---

### Phase 5: Local Deployment

**Goal:** Deploy the trained model locally as a reusable inference module and REST API.

| Step | Task | File | Details |
|------|------|------|---------|
| 5.1 | Download model | — | Download `resume_jd_model.zip` from Kaggle, extract to `models/final-model/` |
| 5.2 | Create inference class | `matcher.py` | `SemanticMatcher` class with `match(resume, jd) -> float` method |
| 5.3 | Create CLI interface | `matcher.py` | Add `if __name__ == "__main__"` with argparse for quick command-line testing |
| 5.4 | Create REST API | `app.py` | Flask API with `POST /match` endpoint accepting JSON `{resume, job_description}` and returning `{similarity_score}` |
| 5.5 | Test end-to-end | — | Run test cases: high-match, low-match, medium-match pairs |

**API Spec:**
```
POST /match
Request:  { "resume": "...", "job_description": "..." }
Response: { "similarity_score": 0.876 }
```

**Deliverable:** Working local inference script + REST API.

---

## File Structure (Final)

```
NLP/
├── solving_semantic_mismatch_kaggle_dataset.md   # Design document
├── quick_start_guide.md                          # Quick start guide
├── synthetic_resume_generator.py                 # Training pair generator
├── requirements.txt                              # Dependencies
├── matcher.py                                    # Inference class + CLI  [NEW]
├── app.py                                        # Flask REST API         [NEW]
├── models/
│   └── final-model/                              # Trained model files    [NEW]
│       ├── config.json
│       ├── tokenizer.json
│       └── model.safetensors
└── notebooks/
    ├── 01_data_preparation.ipynb                 # Data prep notebook     [NEW]
    └── 02_model_training.ipynb                   # Training notebook      [NEW]
```

---

## Execution Order & Dependencies

```
Phase 1 (Local Setup)
    │
    ▼
Phase 2 (Data Preparation)  ──requires──>  Kaggle account + dataset
    │
    ▼
Phase 3 (Model Training)    ──requires──>  Phase 2 output CSVs + GPU
    │
    ▼
Phase 4 (Evaluation)        ──requires──>  Trained model from Phase 3
    │
    ▼
Phase 5 (Local Deployment)  ──requires──>  Exported model .zip
```

---

## Key Technical Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Base model | `all-MiniLM-L6-v2` | Small (22M params), fast inference, strong baseline for semantic similarity |
| Loss function | `CosineSimilarityLoss` | Directly optimizes for cosine similarity — the metric used at inference time |
| Training data | Synthetic pairs from Kaggle JDs | No real resumes available; synthetic generation is practical and legal |
| Pair distribution | 40/30/30 (pos/semi/neg) | Balanced enough to learn discrimination at all similarity levels |
| Framework | Sentence-Transformers | Purpose-built for semantic similarity; simple API wrapping HuggingFace |
| Deployment | Flask API | Lightweight, sufficient for local/prototype use |

---

## Risk & Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Synthetic resumes too simplistic | High | Medium | Diversify templates, add noise, consider LLM-based generation |
| OOM on Kaggle GPU | Medium | Low | Reduce batch size to 8 or 4 |
| Low correlation (< 0.75) | Medium | High | Increase pairs to 20k+, train more epochs, try `all-mpnet-base-v2` |
| Model too large for local inference | Low | Medium | MiniLM-L6-v2 is only ~80MB — fits comfortably on CPU |

---

## Future Improvements (Out of Scope)

- Use LLM (e.g., Claude API) to generate higher-quality synthetic resumes
- Try larger base model (`all-mpnet-base-v2`) for better accuracy
- Add skill-level explainability (which skills matched/missed)
- Dockerize the API for production deployment
- Add human-annotated validation set for more reliable evaluation
- Multi-language support
