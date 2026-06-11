import pytest
import numpy as np
import pandas as pd
from drift_detection.drift_detector import DataDriftDetector, ConceptDriftDetector


class TestDataDriftDetector:
    @pytest.fixture
    def config(self):
        return {
            "monitoring": {
                "drift": {
                    "methods": ["psi", "ks_test"],
                    "psi_threshold": 0.2,
                    "ks_p_value_threshold": 0.05,
                    "window_size": 1000,
                    "check_frequency_minutes": 15,
                },
                "performance": {"thresholds": {"auc_min": 0.72}},
            }
        }

    def test_no_drift_same_distribution(self, config):
        detector = DataDriftDetector(config)
        ref = np.random.normal(0, 1, 1000)
        detector.set_reference("feature_a", ref)
        current = np.random.normal(0, 1, 100)
        result = detector.detect_feature_drift("feature_a", current)
        assert result["drift_detected"] is False

    def test_drift_different_distribution(self, config):
        detector = DataDriftDetector(config)
        ref = np.random.normal(0, 1, 1000)
        detector.set_reference("feature_a", ref)
        current = np.random.normal(5, 1, 100)
        result = detector.detect_feature_drift("feature_a", current)
        assert result["drift_detected"] is True

    def test_psi_computation(self, config):
        detector = DataDriftDetector(config)
        psi = detector.compute_psi(
            np.random.normal(0, 1, 1000),
            np.random.normal(0, 1, 100),
        )
        assert psi >= 0
        assert psi < 1


class TestConceptDriftDetector:
    @pytest.fixture
    def config(self):
        return {
            "monitoring": {
                "performance": {"thresholds": {"auc_min": 0.72}},
            }
        }

    def test_concept_drift_detection(self, config):
        detector = ConceptDriftDetector(config)
        for _ in range(200):
            detector.add_prediction(1, 0.1)
            detector.add_prediction(0, 0.9)
        result = detector.detect_concept_drift(window_size=200)
        assert "drift_detected" in result
