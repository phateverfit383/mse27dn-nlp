import re
from config.sections import SECTION_HEADERS

_section_patterns = {
    section: re.compile(
        r"^(?:" + "|".join(re.escape(h) for h in headers) + r")[:\s\-–—]*$",
        re.IGNORECASE
    )
    for section, headers in SECTION_HEADERS.items()
}

def extract_sections(text):
    sections = {k: "" for k in ["full","summary","skills","projects","experience","education"]}
    sections["full"] = text
    current = None

    for line in text.split("\n"):
        stripped = line.strip()

        if not stripped:
            if current:
                sections[current] += "\n"
            continue

        matched = None
        if len(stripped.split()) <= 6:
            for section, pattern in _section_patterns.items():
                if pattern.match(stripped):
                    matched = section
                    break

        if matched:
            current = matched
        elif current:
            sections[current] += stripped + "\n"

    return sections