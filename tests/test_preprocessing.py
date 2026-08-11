import pytest
import pandas as pd
import numpy as np
from src.preprocessing import (
    load_dataset, validate_columns, preprocess_data, DataPreprocessingError, REQUIRED_COLUMNS
)

def create_sample_raw_df():
    return pd.DataFrame({
        "InvoiceNo": ["536365", "536365", "C536379", "536370", "536370", "536371"],
        "InvoiceDate": ["2010-12-01 08:26:00", "2010-12-01 08:26:00", "2010-12-01 09:41:00", "2010-12-01 08:45:00", "2010-12-01 08:45:00", "2010-12-01 09:00:00"],
        "Quantity": [6, 6, -1, 12, 12, -5],
        "UnitPrice": [2.55, 2.55, 3.50, 1.45, 1.45, 0.00],
        "CustomerID": [17850, 17850, 14527, 12583, 12583, np.nan],
        "Country": ["United Kingdom", "United Kingdom", "United Kingdom", "France", "France", "United Kingdom"]
    })


def test_validate_columns_success():
    df = create_sample_raw_df()
    # Should not raise exception
    validate_columns(df)


def test_validate_columns_missing():
    df = pd.DataFrame({"InvoiceNo": ["12345"], "Quantity": [2]})
    with pytest.raises(DataPreprocessingError) as exc_info:
        validate_columns(df)
    assert "Missing required columns" in str(exc_info.value)


def test_preprocess_data_filtering():
    df_raw = create_sample_raw_df()
    df_clean, stats = preprocess_data(df_raw)

    # 1. TotalAmount calculated correctly
    assert "TotalAmount" in df_clean.columns
    assert (df_clean["TotalAmount"] == df_clean["Quantity"] * df_clean["UnitPrice"]).all()

    # 2. No missing CustomerIDs
    assert df_clean["CustomerID"].isna().sum() == 0

    # 3. No cancelled transactions (InvoiceNo starting with C)
    assert not df_clean["InvoiceNo"].str.startswith("C").any()

    # 4. Positive Quantity and UnitPrice
    assert (df_clean["Quantity"] > 0).all()
    assert (df_clean["UnitPrice"] > 0).all()

    # 5. Deduplication check
    assert len(df_clean) == 2  # Row 0 and Row 3 (Row 1 is duplicate of 0, Row 4 is duplicate of 3)
    assert stats["initial_rows"] == 6
    assert stats["final_rows"] == 2


def test_preprocess_empty_result_raises():
    # DataFrame with only cancellations and missing customer IDs
    df_invalid = pd.DataFrame({
        "InvoiceNo": ["C100", "C101"],
        "InvoiceDate": ["2010-12-01", "2010-12-01"],
        "Quantity": [-1, -2],
        "UnitPrice": [1.0, 2.0],
        "CustomerID": [np.nan, 12345]
    })
    with pytest.raises(DataPreprocessingError) as exc_info:
        preprocess_data(df_invalid)
    assert "Cleaned dataset contains 0 rows" in str(exc_info.value)
