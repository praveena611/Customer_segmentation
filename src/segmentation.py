import logging
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Business Segment Definitions and Fallback Names
SEGMENT_DESCRIPTIONS = {
    "VIP Customers": "Top-tier customers who buy frequently, spend heavily, and purchased very recently.",
    "Loyal Customers": "Consistent high-value shoppers with regular transaction history.",
    "Potential Customers": "Recent buyers with average spending and growth potential.",
    "New Customers": "First-time or recent shoppers with lower order count but active potential.",
    "At-Risk Customers": "Valuable historical spenders who have not purchased in a long time.",
    "Lost Customers": "Inactive customers with low transaction volume and spend who haven't visited recently."
}

SEGMENT_RECOMMENDATIONS = {
    "VIP Customers": [
        "Provide dedicated VIP account managers and priority support.",
        "Grant early access to new product launches and limited edition releases.",
        "Offer exclusive loyalty rewards, zero-fee perks, and personalized appreciation gifts.",
        "Invite to product feedback panels and advisory boards."
    ],
    "Loyal Customers": [
        "Enroll in tier-based loyalty and rewards programs.",
        "Send personalized product recommendations based on past purchases.",
        "Offer cross-sell and up-sell incentives with bundled product discounts.",
        "Encourage brand advocacy with referral referral bonuses."
    ],
    "Potential Customers": [
        "Provide first/next-purchase incentives such as free shipping or discount vouchers.",
        "Send automated onboarding email sequences showcasing top-rated products.",
        "Deliver personalized category promotions to encourage second purchases.",
        "Collect customer feedback and shopping preferences."
    ],
    "New Customers": [
        "Welcome with a personalized welcome email series.",
        "Offer limited-time welcome discount codes for their next purchase.",
        "Highlight customer service resources, top products, and user reviews.",
        "Encourage account creation and newsletter subscription."
    ],
    "At-Risk Customers": [
        "Launch win-back email campaigns with high-value time-sensitive discounts.",
        "Send 'We miss you' personalized product update notifications.",
        "Conduct customer satisfaction surveys to identify friction points.",
        "Offer personalized incentives on items previously viewed or bought."
    ],
    "Lost Customers": [
        "Deploy automated low-cost re-engagement email campaigns.",
        "Provide steep clearance or reactivation offers.",
        "Ask for exit feedback to understand why customer lapsed.",
        "Optimize marketing ad spend by excluding non-responsive lost accounts from paid channels."
    ]
}


def interpret_clusters(rfm_df: pd.DataFrame, cluster_labels: np.ndarray) -> Tuple[pd.DataFrame, Dict[int, str]]:
    """
    Computes average RFM metrics per cluster ID and dynamically maps each cluster ID to a business segment label
    based on relative RFM ranks.
    
    Args:
        rfm_df: DataFrame containing raw RFM columns ['CustomerID', 'Recency', 'Frequency', 'Monetary'].
        cluster_labels: Array of numeric cluster assignments.
        
    Returns:
        Tuple[pd.DataFrame, Dict[int, str]]:
            - Cluster summary DataFrame with columns:
              ['Cluster', 'Segment', 'Customer_Count', 'Avg_Recency', 'Avg_Frequency', 'Avg_Monetary', 'Pct_Customers', 'Pct_Revenue']
            - Mapping dictionary {cluster_id: segment_label}
    """
    df = rfm_df.copy()
    df["Cluster"] = cluster_labels

    cluster_summary = df.groupby("Cluster").agg({
        "CustomerID": "count",
        "Recency": "mean",
        "Frequency": "mean",
        "Monetary": "mean"
    }).reset_index()

    cluster_summary.rename(columns={
        "CustomerID": "Customer_Count",
        "Recency": "Avg_Recency",
        "Frequency": "Avg_Frequency",
        "Monetary": "Avg_Monetary"
    }, inplace=True)

    total_customers = len(df)
    total_revenue = df["Monetary"].sum()

    cluster_summary["Pct_Customers"] = (cluster_summary["Customer_Count"] / total_customers * 100).round(2)
    cluster_summary["Pct_Revenue"] = (
        df.groupby("Cluster")["Monetary"].sum().reset_index()["Monetary"] / max(total_revenue, 1.0) * 100
    ).round(2)

    # Calculate composite RFM scores for dynamic mapping
    # Rank Recency ascending (lower Recency is better)
    recency_rank = cluster_summary["Avg_Recency"].rank(ascending=True)
    # Rank Frequency and Monetary descending (higher is better)
    frequency_rank = cluster_summary["Avg_Frequency"].rank(ascending=False)
    monetary_rank = cluster_summary["Avg_Monetary"].rank(ascending=False)

    num_clusters = len(cluster_summary)
    mapping = {}
    assigned_segments = set()

    # Rule-based dynamic segment mapping per cluster
    for idx, row in cluster_summary.iterrows():
        c_id = int(row["Cluster"])
        r = row["Avg_Recency"]
        f = row["Avg_Frequency"]
        m = row["Avg_Monetary"]

        r_r = recency_rank[idx]
        f_r = frequency_rank[idx]
        m_r = monetary_rank[idx]

        # Logic for segment classification
        if m_r == 1 and f_r <= 2:
            label = "VIP Customers"
        elif r_r == 1 and f_r <= 2:
            label = "VIP Customers"
        elif f_r <= 2 and r_r <= (num_clusters / 2 + 0.5):
            label = "Loyal Customers"
        elif f_r > (num_clusters / 2) and r_r > (num_clusters / 2) and m_r > (num_clusters / 2):
            label = "Lost Customers"
        elif f_r <= (num_clusters / 2) and r_r > (num_clusters / 2):
            label = "At-Risk Customers"
        elif r_r <= 2 and f <= 3:
            label = "New Customers"
        else:
            label = "Potential Customers"

        # Resolve duplicate label assignments by appending cluster identifier if needed
        if label in assigned_segments:
            # Pick alternate distinct label or append index
            candidates = ["VIP Customers", "Loyal Customers", "Potential Customers", "New Customers", "At-Risk Customers", "Lost Customers"]
            unassigned = [c for c in candidates if c not in assigned_segments]
            if unassigned:
                # Select best candidate matching Recency/Monetary priority
                label = unassigned[0]
            else:
                label = f"{label} (Group {c_id})"
                
        assigned_segments.add(label)
        mapping[c_id] = label

    cluster_summary["Segment"] = cluster_summary["Cluster"].map(mapping)

    # Reorder columns for readability
    cols = ["Cluster", "Segment", "Customer_Count", "Avg_Recency", "Avg_Frequency", "Avg_Monetary", "Pct_Customers", "Pct_Revenue"]
    cluster_summary = cluster_summary[cols]

    logger.info("Cluster interpretation mapping:")
    for c_id, seg in mapping.items():
        logger.info(f"  Cluster {c_id} -> {seg}")

    return cluster_summary, mapping


def get_segment_recommendations(segment_name: str) -> List[str]:
    """
    Returns marketing strategy recommendations for a given segment name.
    """
    # Clean segment name if appended with group suffix
    base_name = segment_name.split(" (")[0]
    return SEGMENT_RECOMMENDATIONS.get(base_name, [
        "Analyze customer engagement patterns.",
        "Deliver personalized promotional emails.",
        "Monitor purchase frequency and customer feedback."
    ])


def get_segment_description(segment_name: str) -> str:
    """
    Returns description for a given segment name.
    """
    base_name = segment_name.split(" (")[0]
    return SEGMENT_DESCRIPTIONS.get(base_name, "Custom customer segment identified via K-Means clustering.")
