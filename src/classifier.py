"""
NLP Text Classification Pipeline
Author: Adekola Olagunju
Stack: spaCy, scikit-learn, Hugging Face Transformers, FastAPI
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
import spacy
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

nlp = spacy.load("en_core_web_sm")


def preprocess_text(text: str) -> str:
    """spaCy preprocessing: tokenise, lemmatise, remove stopwords and punctuation."""
    doc = nlp(text.lower())
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and token.lemma_.strip()
    ]
    return " ".join(tokens)


def load_sample_data() -> pd.DataFrame:
    """
    Sample financial news dataset for demonstration.
    In production: replace with your own labelled dataset.
    """
    data = {
        "text": [
            "Company reports strong quarterly earnings beating analyst expectations",
            "Stock market rally continues as inflation fears ease",
            "Central bank raises interest rates to combat rising prices",
            "Merger agreement reached between two major pharmaceutical firms",
            "Cybersecurity breach affects millions of customer accounts",
            "Renewable energy investment surges as governments push green agenda",
            "Supply chain disruptions continue to impact manufacturing sector",
            "Tech layoffs spread as companies cut costs amid economic slowdown",
            "Housing market cools as mortgage rates hit decade highs",
            "Retail sales surge during holiday season exceeding forecasts",
            "Oil prices fall on demand concerns from China slowdown",
            "Startup raises Series B funding to expand AI product",
            "Regulatory approval granted for new cancer treatment drug",
            "Cryptocurrency exchange files for bankruptcy amid liquidity crisis",
            "Trade deficit widens as imports outpace exports significantly",
            "Consumer confidence index rises for third consecutive month",
            "Manufacturing PMI contracts below 50 signalling economic weakness",
            "Bank stress tests reveal strong capital buffers across industry",
            "Government announces new infrastructure spending programme",
            "Corporate debt defaults rise as credit conditions tighten",
        ],
        "label": [
            "positive", "positive", "negative", "neutral",
            "negative", "positive", "negative", "negative",
            "negative", "positive", "negative", "positive",
            "positive", "negative", "negative", "positive",
            "negative", "positive", "positive", "negative",
        ]
    }
    return pd.DataFrame(data)


class NLPClassifier:
    """
    Multi-model NLP text classifier with TF-IDF + SVM/LogReg.
    Includes full evaluation, cross-validation, and joblib serialisation.
    """

    def __init__(self, model_type: str = "svm"):
        self.model_type = model_type
        self.label_encoder = LabelEncoder()
        self.pipeline = self._build_pipeline()
        self.is_fitted = False

    def _build_pipeline(self) -> Pipeline:
        estimator = LinearSVC(C=1.0, max_iter=2000) if self.model_type == "svm" \
            else LogisticRegression(C=1.0, max_iter=1000, random_state=42)

        return Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=10000,
                min_df=1,
                sublinear_tf=True,
            )),
            ("clf", estimator),
        ])

    def preprocess(self, texts: list[str]) -> list[str]:
        logger.info(f"Preprocessing {len(texts)} texts...")
        return [preprocess_text(t) for t in texts]

    def train(self, texts: list[str], labels: list[str]) -> dict:
        X = self.preprocess(texts)
        y = self.label_encoder.fit_transform(labels)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        logger.info(f"Training {self.model_type.upper()} classifier...")
        self.pipeline.fit(X_train, y_train)
        self.is_fitted = True

        # Evaluation
        y_pred = self.pipeline.predict(X_test)
        cv_scores = cross_val_score(self.pipeline, X, y, cv=3, scoring="accuracy")

        report = classification_report(
            y_test, y_pred,
            target_names=self.label_encoder.classes_,
            output_dict=True
        )

        results = {
            "model": self.model_type,
            "test_accuracy": float(report["accuracy"]),
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "classification_report": report,
            "classes": self.label_encoder.classes_.tolist(),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        }

        logger.info(f"Test accuracy: {results['test_accuracy']:.3f}")
        logger.info(f"CV score: {results['cv_mean']:.3f} ± {results['cv_std']:.3f}")

        return results

    def predict(self, texts: list[str]) -> list[dict]:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call train() first.")

        preprocessed = self.preprocess(texts)
        predictions = self.pipeline.predict(preprocessed)
        labels = self.label_encoder.inverse_transform(predictions)

        # Decision scores for confidence proxy
        try:
            scores = self.pipeline.decision_function(preprocessed)
            if scores.ndim == 1:
                confidence = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
            else:
                confidence = scores.max(axis=1)
        except Exception:
            confidence = [1.0] * len(texts)

        return [
            {
                "text": text,
                "label": label,
                "confidence": round(float(conf), 4),
            }
            for text, label, conf in zip(texts, labels, confidence)
        ]

    def save(self, path: str = "models/nlp_classifier.pkl"):
        Path(path).parent.mkdir(exist_ok=True)
        joblib.dump({
            "pipeline": self.pipeline,
            "label_encoder": self.label_encoder,
            "model_type": self.model_type,
        }, path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str = "models/nlp_classifier.pkl") -> "NLPClassifier":
        data = joblib.load(path)
        obj = cls(model_type=data["model_type"])
        obj.pipeline = data["pipeline"]
        obj.label_encoder = data["label_encoder"]
        obj.is_fitted = True
        return obj


def run_training():
    """Main training script."""
    df = load_sample_data()
    logger.info(f"Dataset loaded: {len(df)} samples, {df['label'].nunique()} classes")
    logger.info(f"Class distribution:\n{df['label'].value_counts()}")

    # Train SVM
    svm_clf = NLPClassifier(model_type="svm")
    svm_results = svm_clf.train(df["text"].tolist(), df["label"].tolist())
    svm_clf.save("models/svm_classifier.pkl")

    # Train Logistic Regression
    lr_clf = NLPClassifier(model_type="logistic_regression")
    lr_results = lr_clf.train(df["text"].tolist(), df["label"].tolist())
    lr_clf.save("models/lr_classifier.pkl")

    # Save results
    Path("results").mkdir(exist_ok=True)
    with open("results/evaluation.json", "w") as f:
        json.dump({"svm": svm_results, "logistic_regression": lr_results}, f, indent=2)

    logger.info("\n=== Model Comparison ===")
    logger.info(f"SVM Test Accuracy:  {svm_results['test_accuracy']:.3f}")
    logger.info(f"LR  Test Accuracy:  {lr_results['test_accuracy']:.3f}")

    return svm_clf, lr_clf, svm_results, lr_results


if __name__ == "__main__":
    run_training()
