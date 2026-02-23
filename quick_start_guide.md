# Quick Start Guide: Resume-JD Semantic Matching with Kaggle Dataset

## Overview

This guide will help you quickly get started with training a semantic matching model for resume-JD matching using the Kaggle Jobs Dataset.

**Time to complete**: ~2-3 hours (including training)

---

## Prerequisites

1. **Kaggle Account** - Sign up at https://kaggle.com
2. **Python 3.8+** installed locally (for deployment)
3. **Basic understanding** of Python and Jupyter notebooks

---

## Step 1: Set Up Kaggle Notebook (15 minutes)

### 1.1 Access the Dataset

1. Go to https://www.kaggle.com/datasets/kshitizregmi/jobs-and-job-description
2. Click **"New Notebook"** to create a Kaggle notebook
3. The dataset will be automatically available at `/kaggle/input/jobs-and-job-description/`

### 1.2 Enable GPU

1. In your Kaggle notebook, click **Settings** (gear icon on right)
2. Under **Accelerator**, select **GPU T4 x2** or **GPU P100**
3. Click **Save**

### 1.3 Verify Dataset

Run this in your first cell:

```python
import pandas as pd

# Load dataset
df = pd.read_csv('/kaggle/input/jobs-and-job-description/job_descriptions.csv')

print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(df.head())
```

---

## Step 2: Data Preparation (30 minutes)

### 2.1 Upload Synthetic Resume Generator

1. Download `synthetic_resume_generator.py` from the solution package
2. In Kaggle notebook, click **Add Data** → **Upload**
3. Upload the file

Or create a new cell and paste the entire code from `synthetic_resume_generator.py`

### 2.2 Generate Training Data

Create a new cell and run:

```python
from synthetic_resume_generator import SyntheticResumeGenerator

# Filter for tech jobs (optional but recommended)
tech_keywords = ['developer', 'engineer', 'software', 'data', 'ml', 'web', 'mobile']
df_tech = df[df['Job Title'].str.contains('|'.join(tech_keywords), case=False, na=False)]

print(f"Filtered to {len(df_tech)} tech jobs")

# Generate training pairs
generator = SyntheticResumeGenerator(df_tech)
training_data = generator.create_training_pairs(num_pairs=10000)

# Save
training_data.to_csv('training_pairs.csv', index=False)
print("✓ Training data generated!")
```

### 2.3 Split Data

```python
from sklearn.model_selection import train_test_split

# Split: 70% train, 15% val, 15% test
train_val, test = train_test_split(
    training_data, 
    test_size=0.15, 
    random_state=42,
    stratify=training_data['match_type']
)

train, val = train_test_split(
    train_val,
    test_size=0.176,  # 0.176 * 0.85 ≈ 0.15 of total
    random_state=42,
    stratify=train_val['match_type']
)

# Save splits
train.to_csv('train.csv', index=False)
val.to_csv('validation.csv', index=False)
test.to_csv('test.csv', index=False)

print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
```

---

## Step 3: Train Model (1-2 hours)

### 3.1 Install Dependencies

```python
!pip install sentence-transformers transformers -q
```

### 3.2 Import Libraries

```python
import torch
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
```

### 3.3 Prepare Training Data

```python
def create_examples(df):
    examples = []
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        example = InputExample(
            texts=[row['resume'], row['job_description']],
            label=float(row['similarity_label'])
        )
        examples.append(example)
    return examples

train_examples = create_examples(train)
val_examples = create_examples(val)

train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
```

### 3.4 Train Model

```python
# Load pre-trained model
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Define loss
train_loss = losses.CosineSimilarityLoss(model)

# Create evaluator
evaluator = EmbeddingSimilarityEvaluator.from_input_examples(
    val_examples,
    name='resume-jd-validation'
)

# Train
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    evaluator=evaluator,
    epochs=4,
    warmup_steps=100,
    evaluation_steps=500,
    output_path='./model_output',
    save_best_model=True
)

print("✓ Training complete!")
```

### 3.5 Evaluate Model

```python
from sklearn.metrics import mean_absolute_error
from scipy.stats import pearsonr

# Load best model
best_model = SentenceTransformer('./model_output')

# Predict on test set
predictions = []
ground_truth = []

for idx, row in tqdm(test.iterrows(), total=len(test)):
    emb1 = best_model.encode(row['resume'], convert_to_tensor=True)
    emb2 = best_model.encode(row['job_description'], convert_to_tensor=True)
    
    sim = torch.nn.functional.cosine_similarity(
        emb1.unsqueeze(0), 
        emb2.unsqueeze(0)
    ).item()
    
    predictions.append(sim)
    ground_truth.append(row['similarity_label'])

# Calculate metrics
mae = mean_absolute_error(ground_truth, predictions)
pearson_corr, _ = pearsonr(ground_truth, predictions)

print(f"MAE: {mae:.4f}")
print(f"Pearson Correlation: {pearson_corr:.4f}")
```

### 3.6 Export Model

```python
# Save model
model.save('./final_model')

# Zip for download
!zip -r resume_jd_model.zip ./final_model/

print("✓ Model saved! Download 'resume_jd_model.zip'")
```

---

## Step 4: Local Deployment (30 minutes)

### 4.1 Download Model

1. In Kaggle notebook, go to **Output** tab (right side)
2. Download `resume_jd_model.zip`
3. Extract to your local machine

### 4.2 Set Up Local Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install sentence-transformers torch numpy
```

### 4.3 Create Inference Script

Create `matcher.py`:

```python
from sentence_transformers import SentenceTransformer, util

class SemanticMatcher:
    def __init__(self, model_path='./final_model'):
        self.model = SentenceTransformer(model_path)
    
    def match(self, resume, job_description):
        emb1 = self.model.encode(resume, convert_to_tensor=True)
        emb2 = self.model.encode(job_description, convert_to_tensor=True)
        
        similarity = util.cos_sim(emb1, emb2).item()
        
        return similarity

# Usage
matcher = SemanticMatcher('./final_model')

resume = "Python developer with 5 years experience in ML and web development"
jd = "Looking for experienced Python developer with machine learning background"

score = matcher.match(resume, jd)
print(f"Match score: {score:.3f}")
```

### 4.4 Run Inference

```bash
python matcher.py
```

Expected output:
```
Match score: 0.876
```

---

## Step 5: Test with Real Examples (15 minutes)

### 5.1 Test Cases

```python
test_cases = [
    {
        'resume': 'Senior Python Developer with 6 years of experience. Expert in Django, Flask, machine learning with TensorFlow and scikit-learn. AWS deployment experience.',
        'jd': 'Seeking Senior Python Developer with 5+ years experience. Must have: Python, ML frameworks, web frameworks, cloud experience.',
        'expected': 'HIGH'
    },
    {
        'resume': 'Junior Frontend Developer. 1 year experience with React and JavaScript.',
        'jd': 'Senior Backend Engineer needed. 7+ years experience with Java, Spring Boot, microservices.',
        'expected': 'LOW'
    },
    {
        'resume': 'Data Scientist with Python, R, statistics background. 3 years experience.',
        'jd': 'Data Analyst position. SQL, Python, data visualization. 2-4 years required.',
        'expected': 'MEDIUM'
    }
]

for i, case in enumerate(test_cases, 1):
    score = matcher.match(case['resume'], case['jd'])
    print(f"\nCase {i} ({case['expected']}):")
    print(f"Score: {score:.3f}")
```

---

## Troubleshooting

### Common Issues

**Issue**: "Out of memory" during training
**Solution**: Reduce batch_size from 16 to 8 or 4

**Issue**: Training is very slow
**Solution**: Make sure GPU is enabled in Kaggle settings

**Issue**: Model download fails
**Solution**: Try smaller chunks or use Kaggle API:
```bash
kaggle kernels output YOUR_USERNAME/YOUR_NOTEBOOK -p ./
```

**Issue**: Low correlation score (<0.7)
**Solution**: 
- Generate more training pairs (20k+)
- Train for more epochs (6-8)
- Check data quality

---

## Performance Benchmarks

Expected results on test set:

| Metric | Target | Good | Excellent |
|--------|--------|------|-----------|
| MAE | <0.15 | <0.12 | <0.10 |
| Pearson Correlation | >0.75 | >0.82 | >0.88 |
| Training Time | 60-90 min | 45-60 min | <45 min |

---

## Next Steps

1. **Improve Data Quality**
   - Generate more training pairs (20k-50k)
   - Add human annotations for validation
   - Balance positive/negative ratios

2. **Model Optimization**
   - Try larger models (all-mpnet-base-v2)
   - Experiment with different loss functions
   - Implement ensemble methods

3. **Production Deployment**
   - Create REST API with Flask/FastAPI
   - Add caching layer
   - Set up monitoring

4. **Feature Enhancements**
   - Extract and match specific skills
   - Add explainability (why did it match?)
   - Support multiple languages

---

## Resources

- **Kaggle Dataset**: https://www.kaggle.com/datasets/kshitizregmi/jobs-and-job-description
- **Sentence Transformers Docs**: https://www.sbert.net/
- **Complete Code**: See `solving_semantic_mismatch_kaggle_dataset.md`
- **Support**: Create issue on GitHub or ask on Kaggle discussions

---

## Summary Checklist

- [ ] Created Kaggle notebook with GPU enabled
- [ ] Loaded jobs dataset successfully
- [ ] Generated synthetic training pairs
- [ ] Split data into train/val/test
- [ ] Trained model (4 epochs)
- [ ] Evaluated on test set (MAE < 0.15, Correlation > 0.75)
- [ ] Exported and downloaded model
- [ ] Set up local environment
- [ ] Tested inference locally
- [ ] Verified with real examples

**Congratulations!** 🎉 You now have a working semantic matching system for resume-JD matching!
