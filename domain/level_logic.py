import re
from config.sections import LEVELS

def detect_level(text):

    t = text.lower()

    found = [lvl for lvl in LEVELS if re.search(rf"\b{lvl}\b",t)]

    return max(found,key=lambda x: LEVELS.index(x)) if found else None


def level_consistency(resume_text, jd_text):

    r = detect_level(resume_text)
    j = detect_level(jd_text)

    if not r or not j:
        return 0.5

    diff = abs(LEVELS.index(r) - LEVELS.index(j))

    return {0:1.0,1:0.7}.get(diff,0.3)