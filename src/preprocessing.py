import os
import logging
from typing import Union, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "CustomerID"]

COLUMN_MAPPINGS = {
    "Invoice": "InvoiceNo",
    "Price": "UnitPrice",
    "Customer ID": "CustomerID",
    "Customer_ID": "CustomerID",
    "Customer_Id": "CustomerID",
    "Invoice_No": "InvoiceNo",
    "Unit_Price": "UnitPrice"
}


class DataPreprocessingError(Exception):
    """Custom exception raised during data validation or preprocessing failure."""
    pass


def load_dataset(file_path_or_buffer: Union[str, os.PathLike, pd.DataFrame]) -> pd.DataFrame:
    """
    Loads raw transaction dataset from an Excel/CSV file or returns the input DataFrame directly.
    Supports multi-sheet Excel workbooks by concatenating all sheets.
    
    Args:
        file_path_or_buffer: File path string, Path object, or Pandas DataFrame.
        
    Returns:
        pd.DataFrame: Loaded raw DataFrame.
    """
    if isinstance(file_path_or_buffer, pd.DataFrame):
        df = file_path_or_buffer.copy()
        df.rename(columns=COLUMN_MAPPINGS, inplace=True)
        return df

    if not isinstance(file_path_or_buffer, (str, os.PathLike)):
        raise DataPreprocessingError(f"Unsupported input type: {type(file_path_or_buffer)}")

    path_str = str(file_path_or_buffer)
    if not os.path.exists(path_str):
        raise DataPreprocessingError(f"File not found at path: {path_str}")

    logger.info(f"Loading raw dataset from: {path_str}")
    try:
        if path_str.endswith(".xlsx") or path_str.endswith(".xls"):
            excel_file = pd.ExcelFile(path_str)
            if len(excel_file.sheet_names) > 1:
                logger.info(f"Multiple sheets detected in Excel file ({excel_file.sheet_names}). Combining all sheets...")
                dict_dfs = pd.read_excel(excel_file, sheet_name=None)
                df = pd.concat(dict_dfs.values(), ignore_index=True)
            else:
                df = pd.read_excel(excel_file)
        elif path_str.endswith(".csv"):
            df = pd.read_csv(path_str)
        else:
            raise DataPreprocessingError(f"Unsupported file format for file: {path_str}. Expected .xlsx, .xls, or .csv.")
        
        df.rename(columns=COLUMN_MAPPINGS, inplace=True)
        logger.info(f"Loaded raw dataset with shape {df.shape}")
        return df
    except Exception as e:
        if isinstance(e, DataPreprocessingError):
            raise e
        logger.error(f"Error reading file '{path_str}': {str(e)}")
        raise DataPreprocessingError(f"Failed to read file '{path_str}': {str(e)}") from e


def validate_columns(df: pd.DataFrame) -> None:
    """
    Validates that all required columns are present in the DataFrame.
    """
    df.rename(columns=COLUMN_MAPPINGS, inplace=True)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        msg = f"Missing required columns in dataset: {missing_cols}. Expected columns: {REQUIRED_COLUMNS}"
        logger.error(msg)
        raise DataPreprocessingError(msg)


def preprocess_data(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Executes full data cleaning and preprocessing pipeline on transaction DataFrame.
    """
    df = df_raw.copy()
    df.rename(columns=COLUMN_MAPPINGS, inplace=True)
    validate_columns(df)
    
    initial_rows = len(df)
    stats = {"initial_rows": initial_rows}
    
    # 1. Convert InvoiceDate to datetime
    try:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    except Exception as e:
        raise DataPreprocessingError(f"Failed to parse 'InvoiceDate' column as datetime: {e}") from e

    # Ensure InvoiceNo is string representation
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)

    # 2. Filter missing CustomerID
    df = df.dropna(subset=["CustomerID"])
    # Convert CustomerID to integer or string format without trailing .0
    df["CustomerID"] = df["CustomerID"].astype(int).astype(str)
    stats["after_missing_customer_id"] = len(df)
    stats["removed_missing_customer_id"] = initial_rows - len(df)

    # 3. Filter cancelled transactions (InvoiceNo starts with 'C')
    cancellation_mask = df["InvoiceNo"].str.upper().str.startswith("C")
    df = df[~cancellation_mask]
    stats["after_cancellations"] = len(df)
    stats["removed_cancellations"] = stats["after_missing_customer_id"] - len(df)

    # 4. Filter positive Quantity and UnitPrice
    valid_qty_price_mask = (df["Quantity"] > 0) & (df["UnitPrice"] > 0)
    df = df[valid_qty_price_mask]
    stats["after_valid_qty_price"] = len(df)
    stats["removed_invalid_qty_price"] = stats["after_cancellations"] - len(df)

    # 5. Remove duplicates
    df = df.drop_duplicates()
    stats["after_deduplication"] = len(df)
    stats["removed_duplicates"] = stats["after_valid_qty_price"] - len(df)

    # Check if empty dataset
    if len(df) == 0:
        raise DataPreprocessingError("Cleaned dataset contains 0 rows after preprocessing!")

    # 6. Calculate TotalAmount
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

    stats["final_rows"] = len(df)
    stats["total_removed"] = initial_rows - len(df)

    logger.info(
        f"Preprocessing summary: Initial rows = {stats['initial_rows']} -> "
        f"Final clean rows = {stats['final_rows']} (Removed {stats['total_removed']} rows)"
    )

    return df, stats
