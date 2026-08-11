import pytest
import pandas as pd
import numpy as np
from src.rfm import calculate_rfm, transform_log1p

def create_sample_clean_df():
    return pd.DataFrame({
        "InvoiceNo": ["1001", "1002", "1003", "1004"],
        "InvoiceDate": pd.to_datetime(["2021-01-01", "2021-01-05", "2021-01-10", "2021-01-10"]),
        "Quantity": [2, 1, 5, 3],
        "UnitPrice": [10.0, 50.0, 20.0, 10.0],
        "TotalAmount": [20.0, 50.0, 100.0, 30.0],
        "CustomerID": ["C001", "C001", "C002", "C002"]
    })


def test_calculate_rfm():
    df = create_sample_clean_df()
    ref_date = pd.Timestamp("2021-01-11")
    
    rfm_df, used_ref_date = calculate_rfm(df, reference_date=ref_date)

    assert used_ref_date == ref_date
    assert len(rfm_df) == 2  # C001, C002
    assert set(rfm_df.columns) == {"CustomerID", "Recency", "Frequency", "Monetary"}

    c001 = rfm_df[rfm_df["CustomerID"] == "C001"].iloc[0]
    # Recency: 2021-01-11 minus max(2021-01-05) = 6 days
    assert c001["Recency"] == 6
    # Frequency: unique InvoiceNo = 2 ("1001", "1002")
    assert c001["Frequency"] == 2
    # Monetary: sum TotalAmount = 20 + 50 = 70.0
    assert c001["Monetary"] == 70.0

    c002 = rfm_df[rfm_df["CustomerID"] == "C002"].iloc[0]
    # Recency: 2021-01-11 minus max(2021-01-10) = 1 day
    assert c002["Recency"] == 1
    # Frequency: unique InvoiceNo = 2 ("1003", "1004")
    assert c002["Frequency"] == 2
    # Monetary: sum TotalAmount = 100 + 30 = 130.0
    assert c002["Monetary"] == 130.0


def test_transform_log1p():
    rfm_df = pd.DataFrame({
        "CustomerID": ["C001", "C002"],
        "Recency": [6, 1],
        "Frequency": [2, 2],
        "Monetary": [70.0, 130.0]
    })
    
    rfm_log = transform_log1p(rfm_df)
    
    assert np.isclose(rfm_log.loc[0, "Recency"], np.log1p(6))
    assert np.isclose(rfm_log.loc[0, "Frequency"], np.log1p(2))
    assert np.isclose(rfm_log.loc[0, "Monetary"], np.log1p(70.0))
