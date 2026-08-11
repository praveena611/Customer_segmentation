import os
import shutil
import pytest
import pandas as pd
import numpy as np
from src.rfm import transform_log1p
from src.clustering import (
    scale_features, evaluate_clusters, recommend_k, train_kmeans,
    save_model_artifacts, load_model_artifacts
)
from src.prediction import InferencePipeline

@pytest.fixture
def sample_rfm_df():
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "CustomerID": [f"C{i:03d}" for i in range(n)],
        "Recency": np.random.randint(1, 365, size=n),
        "Frequency": np.random.randint(1, 30, size=n),
        "Monetary": np.random.uniform(20.0, 5000.0, size=n)
    })


def test_scale_features(sample_rfm_df):
    rfm_log = transform_log1p(sample_rfm_df)
    X_scaled, scaler = scale_features(rfm_log)

    assert X_scaled.shape == (100, 3)
    assert np.allclose(X_scaled.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(X_scaled.std(axis=0), 1.0, atol=1e-5)


def test_evaluate_clusters(sample_rfm_df):
    rfm_log = transform_log1p(sample_rfm_df)
    X_scaled, _ = scale_features(rfm_log)
    
    results = evaluate_clusters(X_scaled, k_min=2, k_max=5)
    
    assert set(results.keys()) == {2, 3, 4, 5}
    for k, metrics in results.items():
        assert "inertia" in metrics
        assert "silhouette" in metrics
        assert metrics["inertia"] > 0
        assert -1.0 <= metrics["silhouette"] <= 1.0


def test_train_and_save_load(sample_rfm_df, tmp_path):
    rfm_log = transform_log1p(sample_rfm_df)
    X_scaled, scaler = scale_features(rfm_log)

    kmeans, sil_score = train_kmeans(X_scaled, n_clusters=3, random_state=42)
    assert len(kmeans.labels_) == 100
    assert -1.0 <= sil_score <= 1.0

    metadata = {
        "model_version": "1.0.0",
        "training_date": "2026-08-11",
        "number_of_clusters": 3,
        "silhouette_score": sil_score,
        "cluster_mapping": {"0": "VIP Customers", "1": "Loyal Customers", "2": "Lost Customers"}
    }

    test_models_dir = str(tmp_path / "test_models")
    save_model_artifacts(kmeans, scaler, metadata, models_dir=test_models_dir)

    assert os.path.exists(os.path.join(test_models_dir, "scaler.pkl"))
    assert os.path.exists(os.path.join(test_models_dir, "kmeans.pkl"))
    assert os.path.exists(os.path.join(test_models_dir, "model_metadata.json"))

    loaded_kmeans, loaded_scaler, loaded_meta = load_model_artifacts(test_models_dir)
    assert loaded_meta["number_of_clusters"] == 3
    assert loaded_meta["cluster_mapping"]["0"] == "VIP Customers"
