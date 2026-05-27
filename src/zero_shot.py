"""
Zero-shot classification using Hugging Face Transformers.
Handles low-resource categories without labelled training data.
Author: Adekola Olagunju
"""

from transformers import pipeline
import logging

logger = logging.getLogger(__name__)


class ZeroShotClassifier:
    """
    Zero-shot text classifier using facebook/bart-large-mnli.
    No training data required — ideal for new or rare categories.
    """

    def __init__(self, model_name: str = "facebook/bart-large-mnli"):
        logger.info(f"Loading zero-shot model: {model_name}")
        self.classifier = pipeline("zero-shot-classification", model=model_name)
        logger.info("Zero-shot model loaded.")

    def classify(
        self,
        texts: list[str],
        candidate_labels: list[str],
        multi_label: bool = False,
    ) -> list[dict]:
        """
        Classify texts against candidate labels without any training.

        Args:
            texts: List of input texts
            candidate_labels: List of possible category names
            multi_label: If True, allows multiple labels per text

        Returns:
            List of dicts with text, top label, and scores per label
        """
        results = []
        for text in texts:
            result = self.classifier(text, candidate_labels, multi_label=multi_label)
            results.append({
                "text": text,
                "top_label": result["labels"][0],
                "top_score": round(result["scores"][0], 4),
                "all_labels": {
                    label: round(score, 4)
                    for label, score in zip(result["labels"], result["scores"])
                },
            })
        return results


def run_zero_shot_demo():
    """Demo comparing zero-shot against traditional classifier."""
    zsc = ZeroShotClassifier()

    texts = [
        "Federal Reserve signals further rate hikes to tame inflation",
        "Tech giant announces record-breaking quarterly revenue",
        "New regulation proposed to govern AI systems in financial markets",
        "Merger talks collapse as parties fail to agree on valuation",
    ]

    categories = ["positive", "negative", "neutral", "regulatory", "M&A"]

    logger.info("Running zero-shot classification demo...")
    results = zsc.classify(texts, categories)

    for r in results:
        print(f"\nText: {r['text'][:60]}...")
        print(f"  Top label: {r['top_label']} ({r['top_score']:.3f})")
        print(f"  All scores: {r['all_labels']}")

    return results


if __name__ == "__main__":
    run_zero_shot_demo()
