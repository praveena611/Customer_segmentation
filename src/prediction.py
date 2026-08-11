import logging
from typing import Union, Tuple, Optional
import os
import pandas as pd
import numpy as np

from src.preprocessing import preprocess_data, load_dataset, DataPreprocessingError
from src.rfm import calculate_rfm, transform_log1p
from src.clustering import load_model_artifacts, scale_features
from src.segmentation import get_segment_recommendations, interpret_clusters

logger = logging.getLogger(__name__)


class InferencePipeline:
    """
    Production inference pipeline for predicting customer segments on new transaction data
    using pre-trained scaler and KMeans model artifacts.
    """
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.kmeans, self.scaler, self.metadata = load_model_artifacts(models_dir)
        self.cluster_mapping = self.metadata.get("cluster_mapping", {})
        # Convert JSON string keys back to int if needed
        self.cluster_mapping = {int(k): v for k, v in self.cluster_mapping.items()}
        
        ref_date_str = self.metadata.get("reference_date")
        self.reference_date = pd.to_datetime(ref_date_str) if ref_date_str else None
        
        logger.info(
            f"InferencePipeline initialized successfully with version '{self.metadata.get('model_version')}', "
            f"trained on {self.metadata.get('training_date')}."
        )

    def predict(
        self, data_input: Union[str, os.PathLike, pd.DataFrame]
    ) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Executes prediction pipeline on input dataset:
        1. Preprocessing & Data Cleaning
        2. RFM Calculation
        3. Log1p Transformation
        4. Scaler Transform
        5. KMeans Predict
        6. Segment Mapping
        
        Args:
            data_input: Path to CSV/XLSX or raw pandas DataFrame.
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, dict]:
                - Customer level DataFrame with RFM, Cluster, Segment, and Primary Recommendation.
                - Cluster summary stats DataFrame.
                - Preprocessing metadata dict.
        """
        raw_df = load_dataset(data_input)
        clean_df, prep_stats = preprocess_data(raw_df)
        
        # Calculate RFM using reference date stored in model metadata if available
        rfm_df, ref_date_used = calculate_rfm(clean_df, reference_date=self.reference_date)
        
        # Apply log1p transform
        rfm_log = transform_log1p(rfm_df)
        
        # Scale features using pre-trained scaler
        X_scaled, _ = scale_features(rfm_log, scaler=self.scaler)
        
        # Predict clusters using pre-trained KMeans model
        cluster_predictions = self.kmeans.predict(X_scaled)
        
        results_df = rfm_df.copy()
        results_df["Cluster"] = cluster_predictions
        
        # Map cluster predictions to segment names
        # Fallback to dynamic interpretation if cluster_mapping is missing
        if self.cluster_mapping:
            results_df["Segment"] = results_df["Cluster"].map(
                lambda c: self.cluster_mapping.get(int(c), f"Segment {c}")
            )
        else:
            _, cluster_map = interpret_clusters(rfm_df, cluster_predictions)
            results_df["Segment"] = results_df["Cluster"].map(cluster_map)
            
        # Add primary recommended action
        results_df["Recommended_Action"] = results_df["Segment"].apply(
            lambda s: get_segment_recommendations(s)[0]
        )
        
        # Generate summary stats
        cluster_summary, _ = interpret_clusters(rfm_df, cluster_predictions)
        
        return results_df, cluster_summary, prep_stats
