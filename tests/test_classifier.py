import pytest
from src.classifier import NLPClassifier, preprocess_text, load_sample_data


def test_preprocess_text():
    text = "The company reported strong earnings growth this quarter"
    result = preprocess_text(text)
    assert isinstance(result, str)
    assert len(result) > 0
    assert "the" not in result.split()  # stopwords removed


def test_preprocess_removes_punctuation():
    text = "Profits up! Revenue: £1.2bn."
    result = preprocess_text(text)
    assert "!" not in result
    assert ":" not in result


def test_load_sample_data():
    df = load_sample_data()
    assert len(df) > 0
    assert "text" in df.columns
    assert "label" in df.columns
    assert df["label"].nunique() >= 2


def test_classifier_train_predict():
    df = load_sample_data()
    clf = NLPClassifier(model_type="svm")
    results = clf.train(df["text"].tolist(), df["label"].tolist())

    assert "test_accuracy" in results
    assert results["test_accuracy"] > 0
    assert results["cv_mean"] > 0
    assert clf.is_fitted is True


def test_classifier_predict_output():
    df = load_sample_data()
    clf = NLPClassifier(model_type="logistic_regression")
    clf.train(df["text"].tolist(), df["label"].tolist())

    texts = ["Company beats earnings expectations", "Market crash wipes out gains"]
    predictions = clf.predict(texts)

    assert len(predictions) == 2
    for pred in predictions:
        assert "text" in pred
        assert "label" in pred
        assert "confidence" in pred
        assert pred["label"] in clf.label_encoder.classes_


def test_classifier_not_fitted_raises():
    clf = NLPClassifier(model_type="svm")
    with pytest.raises(RuntimeError, match="not fitted"):
        clf.predict(["some text"])


def test_both_model_types():
    df = load_sample_data()
    for model_type in ["svm", "logistic_regression"]:
        clf = NLPClassifier(model_type=model_type)
        results = clf.train(df["text"].tolist(), df["label"].tolist())
        assert results["test_accuracy"] >= 0
