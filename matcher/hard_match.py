from config.skills import SKILL_WEIGHTS, CORE_SKILLS
from extraction.experience import extract_years

def weighted_skill_overlap(resume_skills, jd_skills):

    if not jd_skills:
        return 0.0

    total = 0
    matched = 0

    for s in jd_skills:

        w = SKILL_WEIGHTS.get(s,1.0)

        total += w

        if s in resume_skills:
            matched += w

    return matched/total if total>0 else 0.0


def core_skill_penalty(resume_skills, jd_skills):

    jd_core = jd_skills & CORE_SKILLS

    if not jd_core:
        return 1.0

    missing_ratio = len(jd_core-resume_skills)/len(jd_core)

    return 1.0 - (missing_ratio*0.4)


def experience_match(resume_text, jd_text):

    r = extract_years(resume_text)
    j = extract_years(jd_text)

    if j == 0:
        return None

    if r == 0:
        return 0.3

    ratio = r/j

    if ratio >= 1:
        return 1.0
    if ratio >= 0.8:
        return 0.85
    if ratio >= 0.6:
        return 0.65

    return round(ratio, 4)