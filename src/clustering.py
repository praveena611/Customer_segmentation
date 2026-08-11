import os
import json
import logging
from datetime import datetime
from typing import Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

logger = logging.getLogger(__name__)

RFM_FEATURES = ["Recency", "Frequency", "Monetary"]


def scale_features(
    rfm_log_df: pd.DataFrame, scaler: Optional[StandardScaler] = None
) -> Tuple[np.ndarray, StandardScaler]:
    """
    Applies StandardScaler to log-transformed RFM features.
    
    If scaler is None, fits a new StandardScaler.
    If scaler is provided, uses transform() without re-fitting.
    
    Returns:
        Tuple[np.ndarray, StandardScaler]: Scaled numpy array and fitted scaler instance.
    """
    X = rfm_log_df[RFM_FEATURES].values
    
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        logger.info("Fitted new StandardScaler on RFM features.")
    else:
        X_scaled = scaler.transform(X)
        logger.info("Applied existing StandardScaler to RFM features.")
        
    return X_scaled, scaler


def evaluate_clusters(X_scaled: np.ndarray, k_min: int = 2, k_max: int = 10) -> Dict[int, Dict[str, float]]:
    """
    Computes Inertia (WCSS) and Silhouette Score for k values from k_min to k_max.
    
    Returns:
        Dict[int, Dict[str, float]]: Map from k -> {"inertia": float, "silhouette": float}
    """
    results = {}
    logger.info(f"Evaluating K-Means for K in range [{k_min}, {k_max}] ...")
    
    for k in range(k_min, k_max + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        inertia = float(kmeans.inertia_)
        sil_score = float(silhouette_score(X_scaled, labels))
        
        results[k] = {
            "inertia": inertia,
            "silhouette": sil_score
        }
        logger.info(f"K={k}: Inertia={inertia:.2f}, Silhouette Score={sil_score:.4f}")
        
    return results


def recommend_k(eval_results: Dict[int, Dict[str, float]], default_k: int = 4) -> int:
    """
    Recommends optimal K based on maximum Silhouette Score among tested K values.
    Fallback to default_k if evaluation results are empty or invalid.
    """
    if not eval_results:
        return default_k
        
    best_k = max(eval_results.keys(), key=lambda k: eval_results[k]["silhouette"])
    logger.info(f"Recommended K based on highest silhouette score ({eval_results[best_k]['silhouette']:.4f}): K={best_k}")
    return best_k


def train_kmeans(X_scaled: np.ndarray, n_clusters: int = 4, random_state: int = 42) -> Tuple[KMeans, float]:
    """
    Fits KMeans model on scaled RFM features.
    
    Returns:
        Tuple[KMeans, float]: Trained KMeans model and its silhouette score.
    """
    logger.info(f"Training KMeans model with n_clusters={n_clusters}, random_state={random_state}...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    
    sil_score = float(silhouette_score(X_scaled, labels))
    logger.info(f"KMeans model trained. Silhouette Score = {sil_score:.4f}")
    
    return kmeans, sil_score


def save_model_artifacts(
    kmeans: KMeans,
    scaler: StandardScaler,
    metadata: Dict[str, Any],
    models_dir: str = "models"
) -> None:
    """
    Persists scaler.pkl, kmeans.pkl, and model_metadata.json into target directory.
    """
    os.makedirs(models_dir, exist_ok=True)
    
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    kmeans_path = os.path.join(models_dir, "kmeans.pkl")
    metadata_path = os.path.join(models_dir, "model_metadata.json")
    
    joblib.dump(scaler, scaler_path)
    joblib.dump(kmeans, kmeans_path)
    
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
        
    logger.info(f"Saved model artifacts to '{models_dir}/'")


def load_model_artifacts(models_dir: str = "models") -> Tuple[KMeans, StandardScaler, Dict[str, Any]]:
    """
    Loads saved scaler, kmeans model, and metadata.
    """
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    kmeans_path = os.path.join(models_dir, "kmeans.pkl")
    metadata_path = os.path.join(models_dir, "model_metadata.json")
    
    if not (os.path.exists(scaler_path) and os.path.exists(kmeans_path) and os.path.exists(metadata_path)):
        raise FileNotFoundError(f"One or more model files missing in '{models_dir}/'. Execute training first.")
        
    scaler = joblib.load(scaler_path)
    kmeans = joblib.load(kmeans_path)
    
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
        
    return kmeans, scaler, metadata
