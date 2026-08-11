import logging
from typing import Optional, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def calculate_rfm(df: pd.DataFrame, reference_date: Optional[pd.Timestamp] = None) -> Tuple[pd.DataFrame, pd.Timestamp]:
    """
    Calculates Recency, Frequency, and Monetary (RFM) values for each customer.
    
    Args:
        df: Cleaned transaction DataFrame containing 'CustomerID', 'InvoiceDate', 'InvoiceNo', 'TotalAmount'.
        reference_date: Optional fixed reference date for Recency calculation.
                        Defaults to max(InvoiceDate) + 1 day.
                        
    Returns:
        Tuple[pd.DataFrame, pd.Timestamp]:
            - RFM DataFrame with columns ['CustomerID', 'Recency', 'Frequency', 'Monetary']
            - reference_date used for calculation
    """
    if df.empty:
        raise ValueError("Cannot calculate RFM on an empty DataFrame.")
        
    required_cols = ["CustomerID", "InvoiceDate", "InvoiceNo", "TotalAmount"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for RFM calculation: {missing}")

    if reference_date is None:
        max_date = df["InvoiceDate"].max()
        reference_date = max_date + pd.Timedelta(days=1)
        
    logger.info(f"Calculating RFM using reference date: {reference_date}")

    rfm = df.groupby("CustomerID").agg({
        "InvoiceDate": lambda dates: (reference_date - dates.max()).days,
        "InvoiceNo": "nunique",
        "TotalAmount": "sum"
    }).reset_index()

    rfm.columns = ["CustomerID", "Recency", "Frequency", "Monetary"]
    
    # Ensure proper data types
    rfm["Recency"] = rfm["Recency"].astype(int)
    rfm["Frequency"] = rfm["Frequency"].astype(int)
    rfm["Monetary"] = rfm["Monetary"].astype(float)
    
    # Handle tiny floating negative noise if any
    rfm["Monetary"] = rfm["Monetary"].apply(lambda x: max(0.0, x))

    logger.info(f"RFM calculated for {len(rfm)} unique customers.")
    return rfm, reference_date


def transform_log1p(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies np.log1p() transformation to RFM features (Recency, Frequency, Monetary).
    
    Why:
    RFM features in transactional data usually display extreme right-skewed distributions.
    K-Means distance metrics (Euclidean distance) are sensitive to outliers and skewness.
    Log transformation log(1 + x) normalizes distributions, stabilizes variance, and ensures
    clustering algorithms evaluate features on a comparable scale.
    """
    rfm_log = rfm_df.copy()
    rfm_features = ["Recency", "Frequency", "Monetary"]
    
    for col in rfm_features:
        rfm_log[col] = np.log1p(rfm_log[col])
        
    return rfm_log
