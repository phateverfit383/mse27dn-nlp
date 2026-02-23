"""
Semantic Matcher — Resume-JD similarity inference.

Usage:
    # As a module
    from matcher import SemanticMatcher
    matcher = SemanticMatcher("models/final-model")
    score = matcher.match(resume_text, jd_text)

    # CLI
    python matcher.py --resume "Python dev with 5 years exp" --jd "Looking for Python developer"
    python matcher.py --interactive
"""

import argparse
import torch
from sentence_transformers import SentenceTransformer, util


DEFAULT_MODEL_PATH = "models/resume_jd_model"


class SemanticMatcher:
    """Compute semantic similarity between a resume and a job description."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.model = SentenceTransformer(model_path)

    def match(self, resume: str, job_description: str) -> float:
        """Return cosine similarity (0-1) between resume and JD."""
        emb_r = self.model.encode(resume, convert_to_tensor=True)
        emb_j = self.model.encode(job_description, convert_to_tensor=True)
        return util.cos_sim(emb_r, emb_j).item()

    def match_batch(
        self,
        resumes: list[str],
        job_descriptions: list[str],
        batch_size: int = 64,
    ) -> list[float]:
        """Return similarity scores for parallel lists of resumes and JDs."""
        emb_r = self.model.encode(resumes, batch_size=batch_size, convert_to_tensor=True)
        emb_j = self.model.encode(job_descriptions, batch_size=batch_size, convert_to_tensor=True)
        scores = torch.nn.functional.cosine_similarity(emb_r, emb_j)
        return scores.cpu().tolist()


def _interactive(matcher: SemanticMatcher) -> None:
    """Run an interactive prompt loop."""
    print("Semantic Matcher — interactive mode  (type 'quit' to exit)\n")
    while True:
        resume = input("Resume > ").strip()
        if resume.lower() in ("quit", "exit", "q"):
            break
        jd = input("JD     > ").strip()
        if jd.lower() in ("quit", "exit", "q"):
            break
        score = matcher.match(resume, jd)
        print(f"Score:   {score:.3f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume-JD Semantic Matcher")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to model dir")
    parser.add_argument("--resume", type=str, help="Resume text")
    parser.add_argument("--jd", type=str, help="Job description text")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    args = parser.parse_args()

    matcher = SemanticMatcher(args.model)

    if args.interactive:
        _interactive(matcher)
    elif args.resume and args.jd:
        score = matcher.match(args.resume, args.jd)
        print(f"Similarity score: {score:.3f}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
