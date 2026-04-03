from gsoc_backend.scripts.evaluate_thresholds import evaluate_rows


def test_evaluation_script_returns_metrics() -> None:
    metrics = evaluate_rows(
        [
            {"label": "High Risk", "predicted_score": "6.2"},
            {"label": "Low Risk", "predicted_score": "1.0"},
            {"label": "Medium Risk", "predicted_score": "3.0"},
        ],
        low_threshold=1.8,
        high_threshold=5.0,
    )
    assert metrics["f1_macro"] == 1.0
