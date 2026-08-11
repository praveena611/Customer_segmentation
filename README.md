# AI-Powered Customer Segmentation using RFM Analysis and K-Means Clustering

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E.svg)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.15+-3F4F75.svg)](https://plotly.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)

---

## 📌 Project Overview

An end-to-end Machine Learning web application designed to analyze customer transaction histories, compute **Recency, Frequency, and Monetary (RFM)** metrics, segment customers using **K-Means Clustering**, interpret numerical clusters into high-value business personas, and serve an interactive **Streamlit Dashboard** complete with real-time customer search, analytics, and batch inference.

---

## 🎯 Problem Statement & Objectives

E-commerce businesses process massive volumes of customer purchase transactions daily. However, treating all customers uniformly leads to inefficient marketing spend and lost revenue opportunities. 

### Key Objectives:
1. **Data Preprocessing & Cleaning**: Clean transactional data by handling missing customer records, eliminating cancelled orders, deduplicating, and computing line-item total spending.
2. **RFM Feature Engineering**: Extract baseline customer behavior metrics:
   - **Recency ($R$)**: Days since the customer's last transaction.
   - **Frequency ($F$)**: Count of unique completed orders per customer.
   - **Monetary ($M$)**: Total revenue accumulated by each customer.
3. **Data Transformation & Feature Scaling**: Mitigate right-skewness using `np.log1p()` and standardize scale using `StandardScaler`.
4. **Optimal K Selection & Clustering**: Evaluate $K \in [2, 10]$ via the **Elbow Method (Inertia/WCSS)** and **Silhouette Score**, training `KMeans(n_clusters=K, random_state=42)`.
5. **Dynamic Cluster Interpretation**: Map numeric cluster IDs dynamically to strategic personas (*VIP Customers*, *Loyal Customers*, *Potential Customers*, *New Customers*, *At-Risk Customers*, *Lost Customers*).
6. **Actionable Marketing Strategies**: Provide tailored business recommendations per customer persona.
7. **Interactive Dashboard**: Serve visual analytics, 2D PCA cluster maps, segment deep dives, customer ID lookup, and file-upload batch prediction via Streamlit.

---

## 📊 Dataset Information

This application is built for the **UCI Online Retail Dataset**, a real-world transaction dataset containing transactions occurring between 01/12/2010 and 09/12/2011 for a UK-based non-store online retailer.

- **Official Source**: [UCI Machine Learning Repository - Online Retail](https://archive.ics.uci.edu/dataset/352/online%2Bretail)
- **File Format**: Excel spreadsheet (`data/Online Retail.xlsx`)

### Key Columns:
- `InvoiceNo`: 6-digit integral number uniquely assigned to each transaction. (Starts with 'C' if cancelled).
- `StockCode`: Product item code.
- `Description`: Product name.
- `Quantity`: Number of units purchased per transaction line item.
- `InvoiceDate`: Timestamp when the transaction was generated.
- `UnitPrice`: Product price per unit ($).
- `CustomerID`: 5-digit integral identifier assigned to each customer.
- `Country`: Customer residence country.

---

## ⚙️ Architecture & Project Structure

```
Customer_segmentation/
│
├── data/
│   └── Online Retail.xlsx         # Primary dataset (auto-downloaded if missing)
│
├── models/
│   ├── kmeans.pkl                 # Trained KMeans model artifact
│   ├── scaler.pkl                 # Trained StandardScaler artifact
│   └── model_metadata.json        # Training timestamp, evaluation, cluster mapping
│
├── src/
│   ├── __init__.py                # Package initialization
│   ├── preprocessing.py           # Data validation, cleaning, and TotalAmount calculation
│   ├── rfm.py                     # RFM feature extraction and log1p transformation
│   ├── clustering.py              # StandardScaler, evaluation (Elbow/Silhouette), KMeans training
│   ├── segmentation.py            # Dynamic cluster interpretation & marketing strategies
│   ├── prediction.py              # Inference pipeline for new data without retraining
│   └── visualization.py           # Plotly interactive visualizers and 2D PCA plot
│
├── app.py                         # Streamlit interactive dashboard
├── train.py                       # CLI model training pipeline runner
├── download_data.py               # Dataset acquisition helper
├── requirements.txt               # Dependency pins
├── Dockerfile                     # Container deployment spec
├── .gitignore                     # Git exclusion rules
├── README.md                      # Documentation
└── tests/                         # Pytest test suite
    ├── test_preprocessing.py
    ├── test_rfm.py
    └── test_clustering.py
```

---

## 💡 Methodology & Technical Details

### 1. Preprocessing Pipeline
- **Validation**: Verifies required columns are present.
- **Cancellation Filtering**: Filters out `InvoiceNo` values beginning with `'C'` (cancellations).
- **Quality Filters**: Retains records with `CustomerID` non-null, `Quantity > 0`, and `UnitPrice > 0`.
- **Deduplication**: Removes identical duplicate rows.
- **Calculated Metric**: Creates `TotalAmount = Quantity * UnitPrice`.

### 2. RFM Feature Extraction & Transformation
- **Reference Date**: Defined as $\max(\text{InvoiceDate}) + 1\text{ day}$.
- **Recency**: $(\text{Reference Date} - \max(\text{InvoiceDate}))_{\text{days}}$.
- **Frequency**: $\text{nunique}(\text{InvoiceNo})$.
- **Monetary**: $\sum(\text{TotalAmount})$.
- **Log Transformation**: Transactional RFM features exhibit heavy positive skewness. Applying $\log(1 + x)$ normalizes distributions, shrinks extreme outlier influence, and stabilizes variance for Euclidean distance-based KMeans clustering.

### 3. Feature Scaling & Clustering
- **StandardScaler**: Standardizes features to zero mean and unit variance.
- **Evaluation**: Calculates WCSS (Inertia) and Silhouette Scores for $K \in [2, 10]$.
- **Model Persistence**: Saves `kmeans.pkl`, `scaler.pkl`, and `model_metadata.json` with model version, training metrics, and cluster mappings.

---

## 🏷️ Customer Segment Personas & Marketing Recommendations

| Segment Persona | Characteristics | Marketing Strategy & Recommendations |
| :--- | :--- | :--- |
| **VIP Customers** | Lowest Recency, Highest Monetary Spend, High Frequency | Exclusive rewards, dedicated support, early access to new releases, advisory invites |
| **Loyal Customers** | Low/Med Recency, High Order Frequency, Solid Spend | Tiered loyalty programs, cross-sell/upsell recommendations, referral bonuses |
| **Potential Customers** | Med/Low Recency, Average Frequency & Spend | Next-purchase discount vouchers, onboarding email series, targeted product recommendations |
| **New Customers** | Very Low Recency, Low Order Count, Active Potential | Welcome onboarding emails, time-limited welcome promo codes, highlight top reviews |
| **At-Risk Customers** | High Recency, High Past Frequency & Spend | Re-engagement win-back discounts, "We miss you" campaigns, satisfaction surveys |
| **Lost Customers** | Highest Recency, Lowest Order Count & Spend | Low-cost automated email campaigns, steep clearance offers, exclude from paid ads |

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.11+
- Pip package manager

### 2. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/your-username/Customer_segmentation.git
cd Customer_segmentation

pip install -r requirements.txt
```

### 3. Model Training (CLI)
To run the automated model training, dataset acquisition, evaluation, and artifact generation:
```bash
python train.py
```
> Option to specify custom K or input dataset:
> `python train.py --data "data/Online Retail.xlsx" --k 4`

### 4. Running the Streamlit Dashboard
Launch the interactive web application:
```bash
streamlit run app.py
```
The dashboard will open automatically in your browser at `http://localhost:8501`.

---

## 🧪 Automated Testing

Execute the test suite via `pytest`:
```bash
python -m pytest tests/
```
All unit tests verify preprocessing filtering, RFM calculation logic, scaling stability, clustering, and artifact persistence.

---

## 🐳 Docker Deployment

### 1. Build Docker Image
```bash
docker build -t customer-segmentation-app .
```

### 2. Run Docker Container
```bash
docker run -d -p 8501:8501 --name customer_segmentation_container customer-segmentation-app
```
Access the application at `http://localhost:8501`.

---

## 📈 Model Evaluation Summary

- **Target Dataset**: UCI Online Retail (`541,909` raw transaction records).
- **Clean Customer Records**: `4,339` unique customer profiles analyzed.
- **Optimal Clusters**: $K = 4$ selected via Silhouette Score maximization.
- **Variance Explained**: 2D PCA captures over $85\%$ of total feature variance.

---

## 🔮 Limitations & Future Enhancements

1. **Dimensionality Extensions**: Integrate product category diversity (e.g. unique product categories purchased) into clustering.
2. **CLV Prediction**: Incorporate Predictive Customer Lifetime Value (CLV) models using BG/NBD and Gamma-Gamma statistical modeling.
3. **Automated Retraining Triggers**: Implement scheduled cron or webhook triggers to update segment assignments automatically as new transaction files land.

---

## 📜 License & Citation

Dataset provided by UCI Machine Learning Repository:
- Chen, D. (2015). Online Retail. UCI Machine Learning Repository. [https://archive.ics.uci.edu/dataset/352/online+retail](https://archive.ics.uci.edu/dataset/352/online%2Bretail)
