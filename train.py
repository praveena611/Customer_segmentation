import os
import argparse
import logging
from datetime import datetime
import pandas as pd

from download_data import download_and_extract_data
from src.preprocessing import load_dataset, preprocess_data
from src.rfm import calculate_rfm, transform_log1p
from src.clustering import (
    scale_features, evaluate_clusters, recommend_k, train_kmeans, save_model_artifacts
)
from src.segmentation import interpret_clusters

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_training_pipeline(data_path: str = None, k_override: int = None, models_dir: str = "models"):
    """
    Executes end-to-end model training, evaluation, cluster interpretation, and artifact persistence.
    """
    logger.info("=== Starting Customer Segmentation Training Pipeline ===")
    
    # 1. Ensure dataset exists
    if data_path is None or not os.path.exists(data_path):
        logger.info("Dataset path not specified or not found. Resolving dataset via download_data...")
        data_path = download_and_extract_data()

    logger.info(f"Target dataset path: {data_path}")

    # 2. Load dataset
    raw_df = load_dataset(data_path)
    
    # 3. Preprocess dataset
    clean_df, prep_stats = preprocess_data(raw_df)
    
    # 4. Calculate RFM
    rfm_df, ref_date = calculate_rfm(clean_df)
    
    # 5. Log1p transformation & scaling
    rfm_log = transform_log1p(rfm_df)
    X_scaled, scaler = scale_features(rfm_log)
    
    # 6. Cluster evaluation (K=2..10)
    eval_results = evaluate_clusters(X_scaled, k_min=2, k_max=10)
    
    # 7. Determine K
    if k_override is not None:
        n_clusters = k_override
        logger.info(f"Using user-specified number of clusters: K={n_clusters}")
    else:
        n_clusters = recommend_k(eval_results, default_k=4)
        logger.info(f"Using recommended number of clusters: K={n_clusters}")

    # 8. Train KMeans
    kmeans, sil_score = train_kmeans(X_scaled, n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.labels_
    
    # 9. Interpret clusters
    cluster_summary, cluster_mapping = interpret_clusters(rfm_df, cluster_labels)
    
    # 10. Prepare metadata
    metadata = {
        "model_version": "1.0.0",
        "training_date": datetime.now().isoformat(),
        "dataset_file": os.path.basename(data_path),
        "raw_dataset_rows": prep_stats["initial_rows"],
        "clean_dataset_rows": prep_stats["final_rows"],
        "number_of_customers": len(rfm_df),
        "reference_date": ref_date.strftime("%Y-%m-%d"),
        "number_of_clusters": n_clusters,
        "silhouette_score": round(sil_score, 4),
        "features_used": ["Recency", "Frequency", "Monetary"],
        "preprocessing_steps": [
            "Column normalization (Invoice -> InvoiceNo, Price -> UnitPrice, Customer ID -> CustomerID)",
            "Multi-sheet aggregation",
            "Missing CustomerID drop",
            "Cancellation filter (InvoiceNo starts with 'C')",
            "Positive Quantity & UnitPrice filter (> 0)",
            "Duplicate rows drop",
            "Log1p transformation",
            "StandardScaler"
        ],
        "cluster_mapping": {str(k): v for k, v in cluster_mapping.items()},
        "cluster_summary": cluster_summary.to_dict(orient="records"),
        "evaluation_metrics": eval_results
    }
    
    # 11. Save model artifacts
    save_model_artifacts(kmeans, scaler, metadata, models_dir=models_dir)
    
    logger.info("=== Training Pipeline Completed Successfully ===")
    logger.info(f"Final Model: K={n_clusters}, Silhouette Score={sil_score:.4f}")
    logger.info("Cluster Summary:")
    print(cluster_summary.to_string(index=False))

    return kmeans, scaler, metadata, rfm_df, cluster_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Customer Segmentation K-Means Model")
    parser.add_argument("--data", type=str, default=None, help="Path to raw dataset")
    parser.add_argument("--k", type=int, default=None, help="Override number of clusters K")
    parser.add_argument("--output", type=str, default="models", help="Directory to save models")
    
    args = parser.parse_args()
    run_training_pipeline(data_path=args.data, k_override=args.k, models_dir=args.output)
