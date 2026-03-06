"""
Flask REST API for Resume-JD semantic matching.

Usage:
    python app.py                         # starts on port 5000
    python app.py --port 8080             # custom port
    python app.py --model models/final-model

Endpoints:
    POST /match   { "resume": "...", "job_description": "..." }
                  -> { "similarity_score": 0.876 }

    GET  /health  -> { "status": "ok" }
"""

import argparse
from flask import Flask, request, jsonify
from flask_cors import CORS
from matcher import SemanticMatcher, DEFAULT_MODEL_PATH
from matcher.hybrid_matcher import HybridMatcher

app = Flask(__name__)
CORS(app)


matcher = HybridMatcher()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/match", methods=["POST"])
def match():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    resume = data.get("resume", "").strip()
    jd = data.get("job_description", "").strip()

    if not resume or not jd:
        return jsonify({
            "error": "Both 'resume' and 'job_description' fields are required"
        }), 400

    score = matcher.match(resume, jd)
    return jsonify({"similarity_score": round(score, 4)})


@app.route("/match/batch", methods=["POST"])
def match_batch():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    pairs = data.get("pairs")
    if not pairs or not isinstance(pairs, list):
        return jsonify({
            "error": "'pairs' must be a list of {resume, job_description} objects"
        }), 400

    resumes = [p.get("resume", "") for p in pairs]
    jds = [p.get("job_description", "") for p in pairs]

    scores = matcher.match_batch(resumes, jds)
    results = [
        {"resume": r[:80] + "...", "similarity_score": round(s, 4)}
        for r, s in zip(resumes, scores)
    ]
    return jsonify({"results": results})


def main():
    global matcher

    parser = argparse.ArgumentParser(description="Resume-JD Matching API")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to model dir")
    parser.add_argument("--port", type=int, default=5000, help="Port number")
    parser.add_argument("--host", default="127.0.0.1", help="Host address")
    args = parser.parse_args()

    print(f"Loading model from {args.model} ...")
    matcher = SemanticMatcher(args.model)
    print(f"Model loaded. Starting server on {args.host}:{args.port}")

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
