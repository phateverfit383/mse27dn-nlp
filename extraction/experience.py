import re
from config.sections import YEAR_PATTERNS

def extract_years(text):
    t = text.lower()
    all_years = []

    for pattern in YEAR_PATTERNS:
        for m in re.finditer(pattern, t):
            groups = [int(g) for g in m.groups() if g and g.isdigit()]
            if groups:
                all_years.append(max(groups))

    return max(all_years) if all_years else 0