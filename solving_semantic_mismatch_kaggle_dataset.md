# Solving Semantic Mismatch Problem in Resume-JD Matching
## Updated Solution Design - Using Kaggle Dataset

## Table of Contents
1. [Detailed Problem Analysis](#1-detailed-problem-analysis)
2. [Solution Approaches](#2-solution-approaches)
3. [Dataset - Kaggle Jobs Dataset](#3-dataset-kaggle-jobs-dataset)
4. [Detailed Implementation](#4-detailed-implementation)
   - [4.1 Data Preparation and Exploration](#41-data-preparation-and-exploration)
   - [4.2 Training Model (Kaggle Notebook)](#42-training-model-kaggle-notebook)
   - [4.3 Local Deployment](#43-local-deployment)
5. [Evaluation and Comparison](#5-evaluation-and-comparison)
6. [Best Practices](#6-best-practices)

---

## 1-2. [Previous sections remain the same]

*Note: Sections 1 and 2 (Problem Analysis and Solution Approaches) remain unchanged from the original document.*

---

## 3. Dataset - Kaggle Jobs Dataset

### 3.1 Dataset Overview

**Source**: Kaggle - Jobs and Job Description Dataset
**URL**: https://www.kaggle.com/datasets/kshitizregmi/jobs-and-job-description

**Dataset Characteristics:**
- **Size**: ~70,000 job postings
- **Format**: CSV file
- **Content**: Job titles, descriptions, requirements, qualifications
- **License**: Open dataset for research and educational purposes
- **Update**: Static snapshot (not real-time)

**Why This Dataset:**
- ✅ Pre-collected and cleaned
- ✅ No legal/ethical crawling concerns
- ✅ Sufficient volume for training
- ✅ Contains detailed job descriptions
- ✅ Immediately available on Kaggle
- ✅ Perfect for fine-tuning BERT models

### 3.2 Dataset Structure

The Kaggle dataset contains the following columns:

```python
# Expected columns in the dataset
DATASET_COLUMNS = {
    'Job Id': 'Unique identifier for each job posting',
    'Job Title': 'Title of the position',
    'Job Description': 'Full job description text',
    'Job Type': 'Full-time, Part-time, Contract, etc.',
    'Job Location': 'Location of the job',
    'Company': 'Company name',
    'Salary': 'Salary information (if available)',
    'Posted Date': 'When the job was posted',
    'Work Type': 'Remote, On-site, Hybrid',
    # Additional columns may vary
}
```

**Sample Record:**

```python
{
    "Job Id": "12345",
    "Job Title": "Senior Python Developer",
    "Job Description": """
        We are seeking an experienced Python Developer...
        Requirements:
        - 5+ years of Python development
        - Experience with Django/Flask
        - Strong knowledge of databases
        - Machine learning experience preferred
        ...
    """,
    "Job Type": "Full-time",
    "Job Location": "San Francisco, CA",
    "Company": "Tech Corp Inc",
    "Salary": "$120,000 - $160,000",
    "Posted Date": "2024-01-15",
    "Work Type": "Remote"
}
```

### 3.3 Data Exploration and Statistics

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv('/kaggle/input/jobs-and-job-description/job_descriptions.csv')

# Basic statistics
print("Dataset Shape:", df.shape)
print("\nColumn Names:", df.columns.tolist())
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Info:")
print(df.info())

# Sample records
print("\nFirst 5 records:")
print(df.head())

# Job Type distribution
print("\nJob Type Distribution:")
print(df['Job Type'].value_counts())

# Job Location - Top 10
print("\nTop 10 Job Locations:")
print(df['Job Location'].value_counts().head(10))

# Description length statistics
df['description_length'] = df['Job Description'].str.len()
print("\nDescription Length Statistics:")
print(df['description_length'].describe())

# Visualization
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Plot 1: Job Type distribution
df['Job Type'].value_counts().plot(kind='bar', ax=axes[0, 0])
axes[0, 0].set_title('Job Type Distribution')
axes[0, 0].set_xlabel('Job Type')
axes[0, 0].set_ylabel('Count')

# Plot 2: Top 15 locations
df['Job Location'].value_counts().head(15).plot(kind='barh', ax=axes[0, 1])
axes[0, 1].set_title('Top 15 Job Locations')
axes[0, 1].set_xlabel('Count')

# Plot 3: Description length distribution
axes[1, 0].hist(df['description_length'], bins=50, edgecolor='black')
axes[1, 0].set_title('Job Description Length Distribution')
axes[1, 0].set_xlabel('Character Count')
axes[1, 0].set_ylabel('Frequency')

# Plot 4: Top 20 companies
df['Company'].value_counts().head(20).plot(kind='barh', ax=axes[1, 1])
axes[1, 1].set_title('Top 20 Companies by Job Postings')
axes[1, 1].set_xlabel('Count')

plt.tight_layout()
plt.savefig('dataset_exploration.png', dpi=300)
plt.show()
```

### 3.4 Creating Resume-JD Pairs for Training

Since this dataset contains only job descriptions (not resumes), we need to create synthetic resume-JD pairs for training our semantic matching model.

**Strategy:**

1. **Positive Pairs (Matching)**: Generate synthetic resumes from job descriptions
2. **Negative Pairs (Non-matching)**: Pair random job descriptions with unrelated resumes
3. **Semi-positive Pairs**: Similar but not exact matches

```python
import random
import numpy as np
from typing import List, Tuple, Dict

class SyntheticResumeGenerator:
    """Generate synthetic resumes from job descriptions for training"""
    
    def __init__(self, job_df: pd.DataFrame):
        self.job_df = job_df
        self.skill_templates = self._load_skill_templates()
    
    def _load_skill_templates(self):
        """Resume templates for different experience levels"""
        return {
            'senior': [
                "Experienced {title} with {years}+ years of industry experience.",
                "Skilled in {skills}.",
                "Proven track record in {domain}.",
                "Strong background in {technical_skills}."
            ],
            'mid': [
                "{title} with {years} years of experience.",
                "Proficient in {skills}.",
                "Experience with {technical_skills}.",
                "Worked on {domain} projects."
            ],
            'junior': [
                "Motivated {title} with {years} years of experience.",
                "Knowledge of {skills}.",
                "Familiar with {technical_skills}.",
                "Eager to work in {domain}."
            ]
        }
    
    def extract_skills_from_jd(self, job_description: str) -> List[str]:
        """Extract skills from job description using keyword matching"""
        
        # Common tech skills to look for
        tech_skills = [
            'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'golang', 'rust',
            'react', 'angular', 'vue', 'node.js', 'django', 'flask', 'spring boot',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform',
            'sql', 'postgresql', 'mysql', 'mongodb', 'redis', 'elasticsearch',
            'machine learning', 'deep learning', 'nlp', 'computer vision', 'ai',
            'rest api', 'graphql', 'microservices', 'agile', 'scrum', 'ci/cd',
            'git', 'jenkins', 'linux', 'bash', 'html', 'css', 'sass'
        ]
        
        description_lower = job_description.lower()
        found_skills = []
        
        for skill in tech_skills:
            if skill in description_lower:
                found_skills.append(skill)
        
        return found_skills
    
    def generate_matching_resume(self, job_row: pd.Series, 
                                 match_quality: str = 'high') -> str:
        """
        Generate a synthetic resume that matches a job description
        
        Args:
            job_row: Row from job dataframe
            match_quality: 'high' (90-100% match), 'medium' (70-85% match), 
                          'low' (50-65% match)
        """
        
        title = job_row['Job Title']
        jd = job_row['Job Description']
        
        # Extract skills from JD
        required_skills = self.extract_skills_from_jd(jd)
        
        # Determine experience level from title
        title_lower = title.lower()
        if any(word in title_lower for word in ['senior', 'lead', 'principal', 'staff']):
            level = 'senior'
            years = random.randint(5, 12)
        elif any(word in title_lower for word in ['junior', 'entry', 'associate']):
            level = 'junior'
            years = random.randint(1, 3)
        else:
            level = 'mid'
            years = random.randint(3, 6)
        
        # Adjust skills based on match quality
        if match_quality == 'high':
            # Include 90-100% of required skills
            num_skills = int(len(required_skills) * random.uniform(0.9, 1.0))
            skills_to_include = random.sample(required_skills, 
                                            min(num_skills, len(required_skills)))
        elif match_quality == 'medium':
            # Include 70-85% of required skills
            num_skills = int(len(required_skills) * random.uniform(0.7, 0.85))
            skills_to_include = random.sample(required_skills, 
                                            min(num_skills, len(required_skills)))
        else:  # low
            # Include 50-65% of required skills
            num_skills = int(len(required_skills) * random.uniform(0.5, 0.65))
            skills_to_include = random.sample(required_skills, 
                                            min(num_skills, len(required_skills)))
        
        # Generate resume text
        templates = self.skill_templates[level]
        resume_parts = []
        
        # Use templates
        for template in random.sample(templates, min(3, len(templates))):
            resume_part = template.format(
                title=title,
                years=years,
                skills=', '.join(skills_to_include[:3]),
                technical_skills=', '.join(skills_to_include[3:6]),
                domain=self._extract_domain(jd)
            )
            resume_parts.append(resume_part)
        
        resume = ' '.join(resume_parts)
        
        return resume
    
    def _extract_domain(self, job_description: str) -> str:
        """Extract domain/industry from job description"""
        domains = {
            'web development': ['web', 'frontend', 'backend', 'full stack'],
            'data science': ['data science', 'analytics', 'data analyst'],
            'machine learning': ['machine learning', 'ml', 'ai', 'deep learning'],
            'devops': ['devops', 'infrastructure', 'cloud', 'deployment'],
            'mobile development': ['mobile', 'ios', 'android', 'react native'],
            'cybersecurity': ['security', 'cybersecurity', 'penetration'],
        }
        
        jd_lower = job_description.lower()
        
        for domain, keywords in domains.items():
            if any(keyword in jd_lower for keyword in keywords):
                return domain
        
        return 'software development'
    
    def create_training_pairs(self, num_pairs: int = 10000) -> pd.DataFrame:
        """
        Create training pairs of resumes and job descriptions
        
        Returns:
            DataFrame with columns: resume, job_description, similarity_label
        """
        
        training_pairs = []
        
        # Positive pairs (high match) - 40%
        num_positive = int(num_pairs * 0.4)
        for _ in range(num_positive):
            job_row = self.job_df.sample(n=1).iloc[0]
            resume = self.generate_matching_resume(job_row, match_quality='high')
            
            training_pairs.append({
                'resume': resume,
                'job_description': job_row['Job Description'],
                'job_title': job_row['Job Title'],
                'similarity_label': random.uniform(0.85, 1.0),
                'match_type': 'positive'
            })
        
        # Semi-positive pairs (medium match) - 30%
        num_semi_positive = int(num_pairs * 0.3)
        for _ in range(num_semi_positive):
            job_row = self.job_df.sample(n=1).iloc[0]
            resume = self.generate_matching_resume(job_row, match_quality='medium')
            
            training_pairs.append({
                'resume': resume,
                'job_description': job_row['Job Description'],
                'job_title': job_row['Job Title'],
                'similarity_label': random.uniform(0.6, 0.85),
                'match_type': 'semi_positive'
            })
        
        # Negative pairs (low match) - 30%
        num_negative = num_pairs - num_positive - num_semi_positive
        for _ in range(num_negative):
            # Get two random different jobs
            jobs = self.job_df.sample(n=2)
            job1 = jobs.iloc[0]
            job2 = jobs.iloc[1]
            
            # Create resume from job1, pair with job2 description
            resume = self.generate_matching_resume(job1, match_quality='low')
            
            training_pairs.append({
                'resume': resume,
                'job_description': job2['Job Description'],
                'job_title': job2['Job Title'],
                'similarity_label': random.uniform(0.0, 0.4),
                'match_type': 'negative'
            })
        
        df_pairs = pd.DataFrame(training_pairs)
        
        # Shuffle
        df_pairs = df_pairs.sample(frac=1).reset_index(drop=True)
        
        return df_pairs

# Usage Example
generator = SyntheticResumeGenerator(df)
training_data = generator.create_training_pairs(num_pairs=10000)

print("Training Data Created:")
print(training_data.head())
print("\nMatch Type Distribution:")
print(training_data['match_type'].value_counts())
print("\nSimilarity Label Statistics:")
print(training_data['similarity_label'].describe())
```

### 3.5 Alternative: Human-Annotated Pairs (Optional)

For even better results, you can manually annotate a smaller set of resume-JD pairs:

```python
# Create annotation interface
def create_annotation_dataset(job_df: pd.DataFrame, num_samples: int = 500):
    """
    Create a dataset for human annotation
    
    Export job descriptions and ask human annotators to:
    1. Rate similarity between resume and JD (0-1 scale)
    2. Identify matched skills
    3. Mark if candidate would be qualified
    """
    
    samples = job_df.sample(n=num_samples)
    
    annotation_template = []
    for idx, row in samples.iterrows():
        annotation_template.append({
            'job_id': row['Job Id'],
            'job_title': row['Job Title'],
            'job_description': row['Job Description'],
            'resume': '',  # To be filled by annotator
            'similarity_score': None,  # 0.0 to 1.0
            'matched_skills': [],  # List of matched skills
            'qualified': None,  # True/False
        })
    
    # Export for annotation
    annotation_df = pd.DataFrame(annotation_template)
    annotation_df.to_csv('jobs_for_annotation.csv', index=False)
    
    return annotation_df
```

### 3.6 Dataset Split Strategy

```python
from sklearn.model_selection import train_test_split

def split_dataset(df_pairs: pd.DataFrame):
    """Split dataset into train, validation, and test sets"""
    
    # First split: 85% train+val, 15% test
    train_val, test = train_test_split(
        df_pairs, 
        test_size=0.15, 
        random_state=42,
        stratify=df_pairs['match_type']  # Maintain distribution
    )
    
    # Second split: 82% train, 18% val (of train_val)
    train, val = train_test_split(
        train_val,
        test_size=0.18,  # 0.18 * 0.85 ≈ 0.15 of total
        random_state=42,
        stratify=train_val['match_type']
    )
    
    print(f"Training set: {len(train)} samples ({len(train)/len(df_pairs)*100:.1f}%)")
    print(f"Validation set: {len(val)} samples ({len(val)/len(df_pairs)*100:.1f}%)")
    print(f"Test set: {len(test)} samples ({len(test)/len(df_pairs)*100:.1f}%)")
    
    # Save splits
    train.to_csv('train.csv', index=False)
    val.to_csv('validation.csv', index=False)
    test.to_csv('test.csv', index=False)
    
    return train, val, test

# Apply split
train_df, val_df, test_df = split_dataset(training_data)
```

**Final Dataset Statistics:**

| Split | Size | Percentage | Match Distribution |
|-------|------|------------|-------------------|
| Training | ~7,000 | 70% | 40% positive, 30% semi, 30% negative |
| Validation | ~1,500 | 15% | Same distribution |
| Test | ~1,500 | 15% | Same distribution |

---

## 4. Detailed Implementation

### 4.1 Data Preparation and Exploration

**File: `data_preparation.ipynb`** (Kaggle Notebook)

This notebook prepares the Kaggle dataset for training.

```python
# Cell 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Cell 2: Load Kaggle dataset
df = pd.read_csv('/kaggle/input/jobs-and-job-description/job_descriptions.csv')

print("Dataset loaded successfully!")
print(f"Shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")

# Cell 3: Data cleaning
def clean_text(text):
    """Clean text data"""
    if pd.isna(text):
        return ""
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove special characters that might cause issues
    text = text.replace('\n', ' ').replace('\r', ' ')
    
    return text.strip()

# Apply cleaning
df['Job Description'] = df['Job Description'].apply(clean_text)
df['Job Title'] = df['Job Title'].apply(clean_text)

# Remove rows with empty descriptions
df = df[df['Job Description'].str.len() > 100]

print(f"\nAfter cleaning: {len(df)} jobs")

# Cell 4: Filter for software/tech jobs
def is_tech_job(title, description):
    """Check if job is tech-related"""
    tech_keywords = [
        'developer', 'engineer', 'programmer', 'software', 'data scientist',
        'data analyst', 'machine learning', 'devops', 'frontend', 'backend',
        'full stack', 'mobile', 'web', 'cloud', 'architect', 'qa', 'tester'
    ]
    
    title_lower = str(title).lower()
    desc_lower = str(description).lower()
    
    return any(keyword in title_lower or keyword in desc_lower 
              for keyword in tech_keywords)

# Filter tech jobs
df['is_tech'] = df.apply(
    lambda row: is_tech_job(row['Job Title'], row['Job Description']), 
    axis=1
)

df_tech = df[df['is_tech']].copy()

print(f"Tech jobs: {len(df_tech)} ({len(df_tech)/len(df)*100:.1f}%)")

# Cell 5: Generate synthetic resume-JD pairs
from synthetic_resume_generator import SyntheticResumeGenerator

generator = SyntheticResumeGenerator(df_tech)
training_pairs = generator.create_training_pairs(num_pairs=10000)

print("Training pairs created!")
print(training_pairs.head())

# Cell 6: Split dataset
train_df, val_df, test_df = split_dataset(training_pairs)

# Cell 7: Visualize data distribution
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Similarity distribution
axes[0, 0].hist(train_df['similarity_label'], bins=50, alpha=0.7, label='Train')
axes[0, 0].hist(val_df['similarity_label'], bins=50, alpha=0.7, label='Val')
axes[0, 0].set_title('Similarity Label Distribution')
axes[0, 0].set_xlabel('Similarity Score')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].legend()

# Match type distribution
train_df['match_type'].value_counts().plot(kind='bar', ax=axes[0, 1])
axes[0, 1].set_title('Match Type Distribution (Train)')
axes[0, 1].set_xlabel('Match Type')
axes[0, 1].set_ylabel('Count')

# Resume length distribution
train_df['resume_length'] = train_df['resume'].str.len()
axes[1, 0].hist(train_df['resume_length'], bins=50, edgecolor='black')
axes[1, 0].set_title('Resume Length Distribution')
axes[1, 0].set_xlabel('Character Count')
axes[1, 0].set_ylabel('Frequency')

# JD length distribution
train_df['jd_length'] = train_df['job_description'].str.len()
axes[1, 1].hist(train_df['jd_length'], bins=50, edgecolor='black')
axes[1, 1].set_title('Job Description Length Distribution')
axes[1, 1].set_xlabel('Character Count')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('data_distribution.png', dpi=300)
plt.show()

# Cell 8: Save prepared data
train_df.to_csv('train_prepared.csv', index=False)
val_df.to_csv('val_prepared.csv', index=False)
test_df.to_csv('test_prepared.csv', index=False)

print("Data preparation complete!")
print(f"Files saved: train_prepared.csv, val_prepared.csv, test_prepared.csv")
```

### 4.2 Training Model (Kaggle Notebook)

**File: `semantic_matching_training.ipynb`**

This notebook trains the semantic matching model using the prepared data.

#### 4.2.1 Setup Environment

```python
# Cell 1: Install dependencies
!pip install sentence-transformers==2.2.2
!pip install transformers==4.30.0
!pip install datasets==2.14.0
!pip install wandb

# Cell 2: Import libraries
import torch
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
import wandb
from tqdm.auto import tqdm

# Initialize experiment tracking
wandb.init(project="resume-jd-matching", name="kaggle-dataset-v1")

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
```

#### 4.2.2 Load Prepared Dataset

```python
# Cell 3: Load prepared data
# Option 1: Load from previous notebook output
train_df = pd.read_csv('../input/prepared-data/train_prepared.csv')
val_df = pd.read_csv('../input/prepared-data/val_prepared.csv')
test_df = pd.read_csv('../input/prepared-data/test_prepared.csv')

# Option 2: Or load original dataset and prepare on the fly
# df = pd.read_csv('/kaggle/input/jobs-and-job-description/job_descriptions.csv')
# [run preparation code here]

print(f"Training samples: {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
print(f"Test samples: {len(test_df)}")

# Cell 4: Verify data quality
print("\nSample training pair:")
sample = train_df.iloc[0]
print(f"Resume: {sample['resume'][:200]}...")
print(f"\nJob Description: {sample['job_description'][:200]}...")
print(f"\nSimilarity Label: {sample['similarity_label']:.2f}")
print(f"Match Type: {sample['match_type']}")
```

#### 4.2.3 Prepare Training Data

```python
# Cell 5: Convert to SentenceTransformer format
def create_examples(df):
    """Convert DataFrame to InputExample list"""
    examples = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Creating examples"):
        example = InputExample(
            texts=[row['resume'], row['job_description']],
            label=float(row['similarity_label'])
        )
        examples.append(example)
    
    return examples

train_examples = create_examples(train_df)
val_examples = create_examples(val_df)

print(f"\nCreated {len(train_examples)} training examples")
print(f"Created {len(val_examples)} validation examples")

# Cell 6: Create DataLoader
batch_size = 16  # Adjust based on GPU memory

train_dataloader = DataLoader(
    train_examples, 
    shuffle=True, 
    batch_size=batch_size
)

print(f"Training batches: {len(train_dataloader)}")
```

#### 4.2.4 Model Training

```python
# Cell 7: Load pre-trained model
model_name = 'sentence-transformers/all-MiniLM-L6-v2'
model = SentenceTransformer(model_name)

print(f"Loaded model: {model_name}")
print(f"Model max sequence length: {model.max_seq_length}")

# Cell 8: Define training configuration
train_loss = losses.CosineSimilarityLoss(model)

print(f"Using loss function: {type(train_loss).__name__}")

# Cell 9: Create evaluator
evaluator = EmbeddingSimilarityEvaluator.from_input_examples(
    val_examples,
    name='resume-jd-validation',
    batch_size=batch_size
)

# Cell 10: Training parameters
num_epochs = 4
warmup_steps = int(len(train_dataloader) * num_epochs * 0.1)

print(f"Training configuration:")
print(f"  Epochs: {num_epochs}")
print(f"  Batch size: {batch_size}")
print(f"  Warmup steps: {warmup_steps}")
print(f"  Training steps per epoch: {len(train_dataloader)}")

# Cell 11: Train model
output_path = './output/resume-jd-model'

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    evaluator=evaluator,
    epochs=num_epochs,
    warmup_steps=warmup_steps,
    evaluation_steps=500,
    output_path=output_path,
    save_best_model=True,
    show_progress_bar=True,
    use_amp=True  # Use automatic mixed precision for faster training
)

print("\nTraining completed!")

# Cell 12: Save final model
final_model_path = './output/final-model'
model.save(final_model_path)

print(f"Model saved to: {final_model_path}")

# Log to wandb
wandb.save(f'{final_model_path}/*')
```

#### 4.2.5 Evaluation on Test Set

```python
# Cell 13: Load best model and evaluate
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr

best_model = SentenceTransformer(output_path)

# Get predictions
print("Generating predictions on test set...")
predictions = []
ground_truth = []

for idx, row in tqdm(test_df.iterrows(), total=len(test_df)):
    resume_emb = best_model.encode(row['resume'], convert_to_tensor=True)
    jd_emb = best_model.encode(row['job_description'], convert_to_tensor=True)
    
    # Cosine similarity
    similarity = torch.nn.functional.cosine_similarity(
        resume_emb.unsqueeze(0), 
        jd_emb.unsqueeze(0)
    ).item()
    
    predictions.append(similarity)
    ground_truth.append(row['similarity_label'])

# Convert to numpy arrays
predictions = np.array(predictions)
ground_truth = np.array(ground_truth)

# Cell 14: Calculate metrics
mse = mean_squared_error(ground_truth, predictions)
mae = mean_absolute_error(ground_truth, predictions)
rmse = np.sqrt(mse)
pearson_corr, _ = pearsonr(ground_truth, predictions)
spearman_corr, _ = spearmanr(ground_truth, predictions)

print("\n" + "="*60)
print("TEST SET EVALUATION RESULTS")
print("="*60)
print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"Pearson Correlation: {pearson_corr:.4f}")
print(f"Spearman Correlation: {spearman_corr:.4f}")

# Cell 15: Analyze by match type
test_df['predicted_similarity'] = predictions

for match_type in ['positive', 'semi_positive', 'negative']:
    subset = test_df[test_df['match_type'] == match_type]
    if len(subset) > 0:
        mae_subset = mean_absolute_error(
            subset['similarity_label'], 
            subset['predicted_similarity']
        )
        print(f"\n{match_type.upper()} pairs:")
        print(f"  Count: {len(subset)}")
        print(f"  MAE: {mae_subset:.4f}")
        print(f"  Avg predicted: {subset['predicted_similarity'].mean():.4f}")
        print(f"  Avg ground truth: {subset['similarity_label'].mean():.4f}")

# Cell 16: Visualization
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Scatter plot: Predicted vs Ground Truth
axes[0].scatter(ground_truth, predictions, alpha=0.5)
axes[0].plot([0, 1], [0, 1], 'r--', label='Perfect prediction')
axes[0].set_xlabel('Ground Truth Similarity')
axes[0].set_ylabel('Predicted Similarity')
axes[0].set_title(f'Prediction vs Ground Truth (Pearson: {pearson_corr:.3f})')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Error distribution
errors = predictions - ground_truth
axes[1].hist(errors, bins=50, edgecolor='black')
axes[1].axvline(x=0, color='r', linestyle='--', label='Zero error')
axes[1].set_xlabel('Prediction Error')
axes[1].set_ylabel('Frequency')
axes[1].set_title(f'Error Distribution (MAE: {mae:.3f})')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('evaluation_results.png', dpi=300)
plt.show()

# Cell 17: Log metrics to wandb
wandb.log({
    "test_mse": mse,
    "test_mae": mae,
    "test_rmse": rmse,
    "test_pearson": pearson_corr,
    "test_spearman": spearman_corr
})

wandb.log({"evaluation_plot": wandb.Image('evaluation_results.png')})

# Cell 18: Test on real examples
print("\n" + "="*60)
print("TESTING ON SAMPLE PAIRS")
print("="*60)

sample_pairs = [
    {
        'resume': "Senior Python Developer with 6 years of experience in machine learning and web development. Expert in Django, Flask, and TensorFlow.",
        'jd': "Looking for experienced Python Developer with ML background. Must have 5+ years experience with Python frameworks and machine learning libraries."
    },
    {
        'resume': "Java Backend Engineer with Spring Boot experience. 4 years in microservices development.",
        'jd': "Seeking Python Developer for data science projects. Required: Python, pandas, scikit-learn, 3+ years experience."
    },
    {
        'resume': "Junior Frontend Developer. 1 year experience with React and JavaScript.",
        'jd': "Senior Full Stack Engineer needed. 7+ years experience, React, Node.js, databases, cloud deployment."
    }
]

for i, pair in enumerate(sample_pairs, 1):
    emb1 = best_model.encode(pair['resume'], convert_to_tensor=True)
    emb2 = best_model.encode(pair['jd'], convert_to_tensor=True)
    
    sim = torch.nn.functional.cosine_similarity(
        emb1.unsqueeze(0), 
        emb2.unsqueeze(0)
    ).item()
    
    print(f"\nPair {i}:")
    print(f"Resume: {pair['resume'][:100]}...")
    print(f"JD: {pair['jd'][:100]}...")
    print(f"Similarity: {sim:.3f}")

# Cell 19: Export model for download
!zip -r resume_jd_model.zip ./output/final-model/

print("\n" + "="*60)
print("Model exported to: resume_jd_model.zip")
print("Download this file for local deployment")
print("="*60)
```

### 4.3 Local Deployment

[This section remains the same as in the original document - see sections 4.2.2 through 4.2.5 from the previous version]

The local deployment code remains unchanged since it works with any trained model, regardless of the training data source.

---

## 5-6. [Evaluation and Best Practices sections remain the same]

---

## Appendix: Complete Workflow Summary

### Step-by-Step Process

**Step 1: Data Preparation** (Kaggle Notebook: `data_preparation.ipynb`)
1. Load Kaggle jobs dataset
2. Filter for tech/software jobs
3. Generate synthetic resume-JD pairs
4. Split into train/val/test sets
5. Export prepared CSVs

**Step 2: Model Training** (Kaggle Notebook: `semantic_matching_training.ipynb`)
1. Load prepared data
2. Convert to SentenceTransformer format
3. Fine-tune BERT model
4. Evaluate on test set
5. Export trained model

**Step 3: Local Deployment** (Local Environment)
1. Download trained model from Kaggle
2. Set up local Python environment
3. Deploy as API, CLI, or Docker container
4. Use for real-time matching

### Key Advantages of Using Kaggle Dataset

✅ **No Legal Concerns**: Pre-collected, licensed data
✅ **Immediate Availability**: Ready to use, no crawling needed
✅ **Sufficient Volume**: 70,000+ job descriptions
✅ **High Quality**: Cleaned and structured data
✅ **Reproducible**: Same dataset for all experiments
✅ **Free GPU**: Train on Kaggle's free GPUs
✅ **Version Control**: Dataset versioning on Kaggle

### Limitations and Mitigation

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| No real resumes | Can't create perfect pairs | Generate synthetic resumes |
| Static snapshot | Not real-time | Acceptable for training |
| May lack diversity | Limited scenarios | Augment with variations |
| No ground truth labels | Need synthetic labels | Use skill matching + templates |

Despite these limitations, this approach provides a practical, legal, and effective way to train a semantic matching model for resume-JD matching.
