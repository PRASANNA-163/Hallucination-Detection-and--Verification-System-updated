"""Downloads every model into the local cache and writes the 'set-up complete' marker.
Used while building the Docker image (so a deployed app starts without downloading anything), and handy to pre-warm a machine:
    python download_models.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from app import detector, embed, retrieval, verifier  # noqa: E402


def signature():
    """Must match app/main.py, which compares it with the marker file at start-up."""
    return "|".join([detector.MODEL, verifier.NLI, embed.MODEL])


def main():
    detector.detector.load()
    verifier._load()
    embed.load()
    retrieval.init_nlp()
    if not embed.ready():
        sys.exit("The embedding model failed to load: " + str(embed.error))
    (pathlib.Path(__file__).parent / "app" / ".models_ready").write_text(signature())
    print("All models are downloaded and ready.")


if __name__ == "__main__":
    main()
