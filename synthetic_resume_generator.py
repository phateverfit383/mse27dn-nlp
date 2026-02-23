# synthetic_resume_generator.py
"""
Synthetic Resume Generator for Training Resume-JD Matching Models

This module generates synthetic resumes from job descriptions to create
training pairs for semantic matching models.

Usage:
    from synthetic_resume_generator import SyntheticResumeGenerator
    
    generator = SyntheticResumeGenerator(job_df)
    training_pairs = generator.create_training_pairs(num_pairs=10000)
"""

import pandas as pd
import numpy as np
import random
from typing import List, Dict, Tuple
import re


class SyntheticResumeGenerator:
    """Generate synthetic resumes from job descriptions for training"""
    
    def __init__(self, job_df: pd.DataFrame, random_seed: int = 42):
        """
        Initialize the resume generator
        
        Args:
            job_df: DataFrame containing job postings
            random_seed: Random seed for reproducibility
        """
        self.job_df = job_df
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        self.skill_templates = self._load_skill_templates()
        self.tech_skills = self._load_tech_skills()
        self.soft_skills = self._load_soft_skills()
        self.domain_keywords = self._load_domain_keywords()
    
    def _load_skill_templates(self) -> Dict[str, List[str]]:
        """Resume templates for different experience levels"""
        return {
            'senior': [
                "Seasoned {title} with {years}+ years of professional experience in {domain}.",
                "Highly skilled in {skills}, with proven expertise in {technical_skills}.",
                "Demonstrated track record of delivering high-quality solutions using {technical_skills}.",
                "Led multiple projects involving {skills} and {domain} technologies.",
                "Strong background in software architecture and {technical_skills}.",
            ],
            'mid': [
                "{title} with {years} years of hands-on experience.",
                "Proficient in {skills} with solid understanding of {domain}.",
                "Experience building applications using {technical_skills}.",
                "Contributed to various {domain} projects using {skills}.",
                "Competent in {technical_skills} and modern development practices.",
            ],
            'junior': [
                "Motivated {title} with {years} years of experience in software development.",
                "Working knowledge of {skills} and {technical_skills}.",
                "Familiar with {domain} concepts and technologies.",
                "Eager to apply {technical_skills} skills in a professional environment.",
                "Quick learner with foundation in {skills}.",
            ]
        }
    
    def _load_tech_skills(self) -> List[str]:
        """Common technical skills to extract"""
        return [
            # Programming Languages
            'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'golang', 
            'rust', 'ruby', 'php', 'swift', 'kotlin', 'scala', 'r',
            
            # Frontend
            'react', 'angular', 'vue', 'vue.js', 'react.js', 'svelte', 'next.js',
            'html', 'css', 'sass', 'less', 'bootstrap', 'tailwind',
            
            # Backend
            'node.js', 'express', 'django', 'flask', 'fastapi', 'spring boot',
            'spring', 'asp.net', 'laravel', 'rails', 'nest.js',
            
            # Databases
            'sql', 'postgresql', 'mysql', 'mongodb', 'redis', 'cassandra',
            'dynamodb', 'elasticsearch', 'oracle', 'sql server',
            
            # Cloud & DevOps
            'aws', 'azure', 'gcp', 'google cloud', 'docker', 'kubernetes',
            'terraform', 'ansible', 'jenkins', 'github actions', 'gitlab ci',
            'circleci', 'ci/cd',
            
            # Data & ML
            'machine learning', 'deep learning', 'nlp', 'computer vision',
            'tensorflow', 'pytorch', 'scikit-learn', 'keras', 'pandas',
            'numpy', 'spark', 'hadoop', 'airflow',
            
            # Mobile
            'react native', 'flutter', 'ios', 'android', 'swift', 'kotlin',
            
            # Other
            'rest api', 'graphql', 'microservices', 'git', 'linux', 'bash',
            'agile', 'scrum', 'jira', 'testing', 'unit testing', 'tdd',
        ]
    
    def _load_soft_skills(self) -> List[str]:
        """Common soft skills"""
        return [
            'strong communication',
            'team collaboration',
            'problem solving',
            'analytical thinking',
            'leadership',
            'time management',
            'adaptability',
            'attention to detail',
        ]
    
    def _load_domain_keywords(self) -> Dict[str, List[str]]:
        """Domain-specific keywords"""
        return {
            'web development': ['web', 'frontend', 'backend', 'full stack', 'full-stack'],
            'data science': ['data science', 'analytics', 'data analyst', 'business intelligence'],
            'machine learning': ['machine learning', 'ml', 'ai', 'deep learning', 'artificial intelligence'],
            'devops': ['devops', 'infrastructure', 'cloud', 'deployment', 'site reliability'],
            'mobile development': ['mobile', 'ios', 'android', 'react native', 'flutter'],
            'cybersecurity': ['security', 'cybersecurity', 'penetration', 'infosec'],
            'data engineering': ['data engineer', 'etl', 'data pipeline', 'big data'],
            'game development': ['game', 'unity', 'unreal', 'game engine'],
            'embedded systems': ['embedded', 'firmware', 'iot', 'raspberry pi'],
        }
    
    def extract_skills_from_jd(self, job_description: str) -> List[str]:
        """
        Extract technical skills from job description
        
        Args:
            job_description: Job description text
            
        Returns:
            List of found skills
        """
        if pd.isna(job_description):
            return []
        
        description_lower = job_description.lower()
        found_skills = []
        
        # Extract technical skills
        for skill in self.tech_skills:
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, description_lower):
                found_skills.append(skill)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_skills = []
        for skill in found_skills:
            if skill not in seen:
                seen.add(skill)
                unique_skills.append(skill)
        
        return unique_skills
    
    def extract_domain(self, job_description: str) -> str:
        """
        Extract domain/industry from job description
        
        Args:
            job_description: Job description text
            
        Returns:
            Domain name
        """
        if pd.isna(job_description):
            return 'software development'
        
        jd_lower = job_description.lower()
        
        # Count matches for each domain
        domain_scores = {}
        for domain, keywords in self.domain_keywords.items():
            score = sum(1 for keyword in keywords if keyword in jd_lower)
            if score > 0:
                domain_scores[domain] = score
        
        # Return domain with highest score
        if domain_scores:
            return max(domain_scores, key=domain_scores.get)
        
        return 'software development'
    
    def determine_experience_level(self, job_title: str, job_description: str) -> Tuple[str, int]:
        """
        Determine experience level from job title and description
        
        Args:
            job_title: Job title
            job_description: Job description
            
        Returns:
            Tuple of (level, years_experience)
        """
        title_lower = str(job_title).lower()
        desc_lower = str(job_description).lower()
        
        # Check title for seniority keywords
        if any(word in title_lower for word in ['senior', 'lead', 'principal', 'staff', 'architect']):
            level = 'senior'
            years = random.randint(5, 12)
        elif any(word in title_lower for word in ['junior', 'entry', 'associate', 'graduate']):
            level = 'junior'
            years = random.randint(1, 3)
        else:
            # Check description for experience requirements
            if 'years' in desc_lower:
                # Try to extract years requirement
                import re
                years_match = re.search(r'(\d+)\+?\s*years?', desc_lower)
                if years_match:
                    required_years = int(years_match.group(1))
                    if required_years >= 5:
                        level = 'senior'
                        years = random.randint(5, 10)
                    elif required_years >= 3:
                        level = 'mid'
                        years = random.randint(3, 6)
                    else:
                        level = 'junior'
                        years = random.randint(1, 3)
                else:
                    level = 'mid'
                    years = random.randint(3, 6)
            else:
                level = 'mid'
                years = random.randint(3, 6)
        
        return level, years
    
    def generate_matching_resume(self, 
                                job_row: pd.Series, 
                                match_quality: str = 'high') -> str:
        """
        Generate a synthetic resume that matches a job description
        
        Args:
            job_row: Row from job dataframe
            match_quality: 'high' (90-100% match), 'medium' (70-85% match), 
                          'low' (50-65% match)
        
        Returns:
            Generated resume text
        """
        title = job_row.get('Job Title', 'Software Developer')
        jd = job_row.get('Job Description', '')
        
        # Extract information from JD
        required_skills = self.extract_skills_from_jd(jd)
        domain = self.extract_domain(jd)
        level, years = self.determine_experience_level(title, jd)
        
        # Determine how many skills to include based on match quality
        if match_quality == 'high':
            # Include 90-100% of required skills
            skill_ratio = random.uniform(0.9, 1.0)
        elif match_quality == 'medium':
            # Include 70-85% of required skills
            skill_ratio = random.uniform(0.7, 0.85)
        else:  # low
            # Include 50-65% of required skills
            skill_ratio = random.uniform(0.5, 0.65)
        
        num_skills = max(1, int(len(required_skills) * skill_ratio))
        skills_to_include = random.sample(required_skills, min(num_skills, len(required_skills)))
        
        # Generate resume text using templates
        templates = self.skill_templates[level]
        num_templates = random.randint(2, 4)
        selected_templates = random.sample(templates, min(num_templates, len(templates)))
        
        resume_parts = []
        
        for template in selected_templates:
            # Split skills for different placeholders
            skills_group1 = ', '.join(skills_to_include[:3]) if len(skills_to_include) >= 3 else ', '.join(skills_to_include)
            skills_group2 = ', '.join(skills_to_include[3:6]) if len(skills_to_include) > 3 else skills_group1
            
            resume_part = template.format(
                title=title,
                years=years,
                skills=skills_group1 if skills_group1 else 'various technologies',
                technical_skills=skills_group2 if skills_group2 else 'modern tools',
                domain=domain
            )
            resume_parts.append(resume_part)
        
        # Add soft skills occasionally
        if random.random() > 0.5:
            soft_skill = random.choice(self.soft_skills)
            resume_parts.append(f"Known for {soft_skill} and effective collaboration.")
        
        # Join all parts
        resume = ' '.join(resume_parts)
        
        return resume
    
    def create_training_pairs(self, 
                             num_pairs: int = 10000,
                             positive_ratio: float = 0.4,
                             semi_positive_ratio: float = 0.3) -> pd.DataFrame:
        """
        Create training pairs of resumes and job descriptions
        
        Args:
            num_pairs: Total number of pairs to generate
            positive_ratio: Ratio of high-match pairs (default 40%)
            semi_positive_ratio: Ratio of medium-match pairs (default 30%)
        
        Returns:
            DataFrame with columns: resume, job_description, similarity_label, match_type
        """
        training_pairs = []
        
        # Calculate counts for each type
        num_positive = int(num_pairs * positive_ratio)
        num_semi_positive = int(num_pairs * semi_positive_ratio)
        num_negative = num_pairs - num_positive - num_semi_positive
        
        print(f"Generating {num_pairs} training pairs:")
        print(f"  Positive (high match): {num_positive}")
        print(f"  Semi-positive (medium match): {num_semi_positive}")
        print(f"  Negative (low match): {num_negative}")
        
        # Generate positive pairs (high match)
        print("\nGenerating positive pairs...")
        for i in range(num_positive):
            if i % 1000 == 0:
                print(f"  Progress: {i}/{num_positive}")
            
            job_row = self.job_df.sample(n=1).iloc[0]
            resume = self.generate_matching_resume(job_row, match_quality='high')
            
            training_pairs.append({
                'resume': resume,
                'job_description': job_row.get('Job Description', ''),
                'job_title': job_row.get('Job Title', ''),
                'similarity_label': random.uniform(0.85, 1.0),
                'match_type': 'positive'
            })
        
        # Generate semi-positive pairs (medium match)
        print("\nGenerating semi-positive pairs...")
        for i in range(num_semi_positive):
            if i % 1000 == 0:
                print(f"  Progress: {i}/{num_semi_positive}")
            
            job_row = self.job_df.sample(n=1).iloc[0]
            resume = self.generate_matching_resume(job_row, match_quality='medium')
            
            training_pairs.append({
                'resume': resume,
                'job_description': job_row.get('Job Description', ''),
                'job_title': job_row.get('Job Title', ''),
                'similarity_label': random.uniform(0.6, 0.85),
                'match_type': 'semi_positive'
            })
        
        # Generate negative pairs (low match)
        print("\nGenerating negative pairs...")
        for i in range(num_negative):
            if i % 1000 == 0:
                print(f"  Progress: {i}/{num_negative}")
            
            # Get two different random jobs
            jobs = self.job_df.sample(n=2)
            job1 = jobs.iloc[0]
            job2 = jobs.iloc[1]
            
            # Create resume from job1, pair with job2 description
            # Or just use very different jobs
            if random.random() > 0.5:
                resume = self.generate_matching_resume(job1, match_quality='low')
                jd = job2.get('Job Description', '')
            else:
                # Even more mismatch - completely unrelated
                resume = self.generate_matching_resume(job1, match_quality='medium')
                jd = job2.get('Job Description', '')
            
            training_pairs.append({
                'resume': resume,
                'job_description': jd,
                'job_title': job2.get('Job Title', ''),
                'similarity_label': random.uniform(0.0, 0.4),
                'match_type': 'negative'
            })
        
        # Create DataFrame
        df_pairs = pd.DataFrame(training_pairs)
        
        # Shuffle
        df_pairs = df_pairs.sample(frac=1).reset_index(drop=True)
        
        print(f"\n✓ Generated {len(df_pairs)} total pairs")
        print("\nMatch type distribution:")
        print(df_pairs['match_type'].value_counts())
        print("\nSimilarity label statistics:")
        print(df_pairs['similarity_label'].describe())
        
        return df_pairs


# Example usage
if __name__ == "__main__":
    # Load job dataset
    df = pd.read_csv('job_descriptions.csv')
    
    # Create generator
    generator = SyntheticResumeGenerator(df)
    
    # Generate training pairs
    training_data = generator.create_training_pairs(num_pairs=10000)
    
    # Save to CSV
    training_data.to_csv('training_pairs.csv', index=False)
    
    print("\n✓ Training data saved to training_pairs.csv")
    
    # Show examples
    print("\n" + "="*80)
    print("SAMPLE PAIRS")
    print("="*80)
    
    for match_type in ['positive', 'semi_positive', 'negative']:
        sample = training_data[training_data['match_type'] == match_type].iloc[0]
        print(f"\n{match_type.upper()} EXAMPLE:")
        print(f"Resume: {sample['resume'][:200]}...")
        print(f"JD: {sample['job_description'][:200]}...")
        print(f"Similarity: {sample['similarity_label']:.2f}")
