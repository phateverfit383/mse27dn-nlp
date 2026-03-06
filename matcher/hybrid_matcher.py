from sentence_transformers import SentenceTransformer, util

from config.weights import WEIGHTS, MODEL_PATH

from extraction.sections import extract_sections
from extraction.skills import extract_skills, skills_to_text

from hard_match import (
    weighted_skill_overlap,
    experience_match,
    core_skill_penalty
)

from domain.domain_logic import domain_alignment
from domain.level_logic import level_consistency


class HybridMatcher:

    def __init__(self, model_path=MODEL_PATH):
        self.model = SentenceTransformer(model_path)

    def match(self, resume_text, jd_text):

        r = extract_sections(resume_text)
        j = extract_sections(jd_text)

        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(jd_text)

        skill_score = weighted_skill_overlap(resume_skills, jd_skills)
        exp_score = experience_match(resume_text, jd_text)
        domain_score = domain_alignment(resume_skills, jd_skills)
        level_score = level_consistency(resume_text, jd_text)

        r_texts = [
            r["full"],
            r["summary"],
            r["projects"],
            skills_to_text(resume_skills)
        ]

        j_texts = [
            j["full"],
            j["summary"],
            j["projects"],
            skills_to_text(jd_skills)
        ]

        embeddings = self.model.encode(
            r_texts + j_texts,
            convert_to_tensor=True,
            batch_size=8
        )

        n = len(r_texts)

        keys = [
            "semantic_full",
            "semantic_summary",
            "semantic_projects",
            "semantic_skills"
        ]

        sem_scores = {}

        for i, key in enumerate(keys):

            if r_texts[i] and j_texts[i]:
                sem_scores[key] = util.cos_sim(
                    embeddings[i],
                    embeddings[i+n]
                ).item()
            else:
                sem_scores[key] = 0

        semantic_part = sum(
            WEIGHTS[k] * sem_scores[k]
            for k in keys
        )

        exp_val = exp_score if exp_score is not None else 0.5

        hard_part = (
            WEIGHTS["skill_overlap"]     * skill_score +
            WEIGHTS["experience_match"]  * exp_val +
            WEIGHTS["domain_alignment"]  * domain_score +
            WEIGHTS["level_consistency"] * level_score
        )

        final = semantic_part + hard_part

        final *= core_skill_penalty(resume_skills, jd_skills)

        if len(resume_text.split()) < 50:
            final *= 0.9

        final = max(0, min(final, 1))

        return round(final, 4)