import re
from flashtext import KeywordProcessor
from config.skills import CANONICAL_SKILLS, SKILL_ALIASES

keyword_processor = KeywordProcessor(case_sensitive=False)

for skill in CANONICAL_SKILLS:
    keyword_processor.add_keyword(skill, skill)

for alias, canonical in SKILL_ALIASES.items():
    keyword_processor.add_keyword(alias, canonical)


def extract_skills(text):
    cleaned = re.sub(r"[^\w\s\+\#\.\/]", " ", text.lower())
    return set(keyword_processor.extract_keywords(cleaned))


def skills_to_text(skills):
    return " ".join(sorted(skills))