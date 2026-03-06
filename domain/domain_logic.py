from collections import Counter
from config.domains import DOMAIN_MAP, DOMAIN_WEIGHTS, ADJACENT_DOMAINS

def detect_domain(skills):

    domain_scores = Counter()

    for s in skills:
        if s in DOMAIN_MAP:
            d = DOMAIN_MAP[s]
            domain_scores[d] += DOMAIN_WEIGHTS.get(d,1.0)

    if not domain_scores:
        return None, domain_scores

    return domain_scores.most_common(1)[0][0], domain_scores


def domain_alignment(resume_skills, jd_skills):

    r_domain, r_scores = detect_domain(resume_skills)
    j_domain, j_scores = detect_domain(jd_skills)

    if not r_domain or not j_domain:
        return 0.5

    if r_domain == j_domain:
        return 1.0

    r_top = {d for d,_ in r_scores.most_common(2)}
    j_top = {d for d,_ in j_scores.most_common(2)}

    if r_top & j_top:
        return 0.7

    if j_domain in ADJACENT_DOMAINS.get(r_domain,set()):
        return 0.5

    return 0.2