import os
import shutil
import zipfile
import urllib.request
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

USER_DOWNLOADS_ZIP = r"C:\Users\praveena\Downloads\online+retail+ii.zip"
UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def download_and_extract_data() -> str:
    """
    Acquires the dataset either from local user downloads, existing data directory, or UCI archive.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # 1. Check existing dataset in data/
    existing_xlsx = [f for f in os.listdir(DATA_DIR) if f.endswith('.xlsx')]
    if "online_retail_II.xlsx" in existing_xlsx:
        path = os.path.join(DATA_DIR, "online_retail_II.xlsx")
        logger.info(f"Using existing Online Retail II dataset at: {path}")
        return path
    elif "Online Retail.xlsx" in existing_xlsx:
        path = os.path.join(DATA_DIR, "Online Retail.xlsx")
        logger.info(f"Using existing Online Retail dataset at: {path}")
        return path
    elif existing_xlsx:
        path = os.path.join(DATA_DIR, existing_xlsx[0])
        logger.info(f"Using existing dataset at: {path}")
        return path

    # 2. Check local user downloads zip
    if os.path.exists(USER_DOWNLOADS_ZIP):
        logger.info(f"Extracting user provided dataset from: {USER_DOWNLOADS_ZIP} ...")
        try:
            with zipfile.ZipFile(USER_DOWNLOADS_ZIP, 'r') as zip_ref:
                zip_ref.extractall(DATA_DIR)
            extracted = [f for f in os.listdir(DATA_DIR) if f.endswith('.xlsx')]
            if extracted:
                target_path = os.path.join(DATA_DIR, extracted[0])
                logger.info(f"Successfully extracted dataset to: {target_path}")
                return target_path
        except Exception as e:
            logger.warning(f"Failed to extract local download zip ({USER_DOWNLOADS_ZIP}): {e}")

    # 3. Fallback to UCI URL download
    zip_path = os.path.join(DATA_DIR, "online_retail.zip")
    logger.info(f"Downloading fallback dataset from {UCI_DATASET_URL} ...")
    
    try:
        req = urllib.request.Request(UCI_DATASET_URL, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(zip_path, 'wb') as out_file:
            out_file.write(response.read())
            
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
            
        if os.path.exists(zip_path):
            os.remove(zip_path)
            
        extracted = [f for f in os.listdir(DATA_DIR) if f.endswith('.xlsx')]
        if extracted:
            target_path = os.path.join(DATA_DIR, extracted[0])
            logger.info(f"Extracted UCI dataset to: {target_path}")
            return target_path
        raise FileNotFoundError("Extracted dataset file not found in zip archive.")
            
    except Exception as e:
        logger.error(f"Failed to acquire dataset: {e}")
        raise

if __name__ == "__main__":
    download_and_extract_data()
