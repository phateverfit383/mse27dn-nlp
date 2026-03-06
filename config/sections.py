SECTION_HEADERS = {
    "summary": [
        "summary","profile","objective","about me","about","introduction",
        "professional summary","career objective","career summary","overview","bio"
    ],
    "skills": [
        "skills","technical skills","core competencies","technologies",
        "tech stack","key skills","tools","programming languages"
    ],
    "projects": [
        "projects","project experience","personal projects",
        "side projects","notable projects","portfolio"
    ],
    "experience": [
        "experience","work experience","employment",
        "work history","professional experience"
    ],
    "education": [
        "education","academic background","degrees"
    ]
}

LEVELS = ["intern", "junior", "mid", "senior", "lead", "principal"]

YEAR_PATTERNS = [
    r"(\d+)\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:of\s+)?(?:professional\s+)?experience",
    r"experience\s+of\s+(\d+)\+?\s*(?:years?|yrs?)",
    r"(\d+)\+?\s*(?:years?|yrs?)\s+(?:working|building|developing)",
    r"over\s+(\d+)\s+(?:years?|yrs?)",
    r"(\d+)\s*[-–]\s*(\d+)\s*(?:years?|yrs?)",
]
