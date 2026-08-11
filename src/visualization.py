import logging
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

# Modern Color Palette
COLORS = ["#6366F1", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899", "#14B8A6", "#3B82F6"]


def plot_rfm_distributions(rfm_df: pd.DataFrame) -> go.Figure:
    """
    Creates 3 subplots for Recency, Frequency, and Monetary distributions.
    """
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Recency Distribution (Days)", "Frequency Distribution (Orders)", "Monetary Distribution ($)")
    )

    fig.add_trace(
        go.Histogram(x=rfm_df["Recency"], name="Recency", marker_color="#6366F1", nbinsx=30),
        row=1, col=1
    )
    fig.add_trace(
        go.Histogram(x=rfm_df["Frequency"], name="Frequency", marker_color="#10B981", nbinsx=30),
        row=1, col=2
    )
    fig.add_trace(
        go.Histogram(x=rfm_df["Monetary"], name="Monetary", marker_color="#F59E0B", nbinsx=30),
        row=1, col=3
    )

    fig.update_layout(
        title_text="<b>RFM Feature Distributions</b>",
        title_x=0.5,
        template="plotly_white",
        showlegend=False,
        height=380,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig


def plot_rfm_boxplots(rfm_df: pd.DataFrame) -> go.Figure:
    """
    Creates box plots for log1p-transformed RFM variables to visualize distributions and outliers.
    """
    rfm_log = rfm_df.copy()
    for col in ["Recency", "Frequency", "Monetary"]:
        rfm_log[col] = np.log1p(rfm_log[col])

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Log(Recency + 1)", "Log(Frequency + 1)", "Log(Monetary + 1)")
    )

    fig.add_trace(
        go.Box(y=rfm_log["Recency"], name="Recency", marker_color="#6366F1", boxmean=True),
        row=1, col=1
    )
    fig.add_trace(
        go.Box(y=rfm_log["Frequency"], name="Frequency", marker_color="#10B981", boxmean=True),
        row=1, col=2
    )
    fig.add_trace(
        go.Box(y=rfm_log["Monetary"], name="Monetary", marker_color="#F59E0B", boxmean=True),
        row=1, col=3
    )

    fig.update_layout(
        title_text="<b>Log-Transformed RFM Box Plots</b>",
        title_x=0.5,
        template="plotly_white",
        showlegend=False,
        height=380,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig


def plot_correlation_heatmap(rfm_df: pd.DataFrame) -> go.Figure:
    """
    Creates a correlation matrix heatmap for RFM features.
    """
    corr = rfm_df[["Recency", "Frequency", "Monetary"]].corr()

    fig = px.imshow(
        corr,
        text_auto=".3f",
        aspect="auto",
        color_continuous_scale="Blues",
        title="<b>RFM Correlation Heatmap</b>",
        labels=dict(color="Correlation")
    )
    fig.update_layout(
        title_x=0.5,
        template="plotly_white",
        height=380,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig


def plot_elbow_and_silhouette(eval_results: Dict[int, Dict[str, float]]) -> go.Figure:
    """
    Creates dual-axis evaluation chart for Elbow Method (Inertia) and Silhouette Scores across K=2..10.
    """
    ks = list(eval_results.keys())
    inertias = [eval_results[k]["inertia"] for k in ks]
    silhouettes = [eval_results[k]["silhouette"] for k in ks]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=ks, y=inertias, mode="lines+markers", name="Inertia (WCSS)",
            line=dict(color="#EF4444", width=3), marker=dict(size=8)
        ),
        secondary_y=False
    )

    fig.add_trace(
        go.Scatter(
            x=ks, y=silhouettes, mode="lines+markers", name="Silhouette Score",
            line=dict(color="#6366F1", width=3, dash="dash"), marker=dict(size=8)
        ),
        secondary_y=True
    )

    fig.update_xaxes(title_text="Number of Clusters (K)")
    fig.update_yaxes(title_text="Inertia (WCSS)", secondary_y=False)
    fig.update_yaxes(title_text="Silhouette Score", secondary_y=True)

    fig.update_layout(
        title_text="<b>Cluster Evaluation: Elbow Method & Silhouette Score</b>",
        title_x=0.5,
        template="plotly_white",
        legend=dict(x=0.65, y=0.95),
        height=400,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig


def plot_pca_clusters(X_scaled: np.ndarray, results_df: pd.DataFrame) -> go.Figure:
    """
    Applies 2D PCA to scaled RFM features and generates a cluster scatter plot.
    """
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(X_scaled)
    var_explained = pca.explained_variance_ratio_

    pca_df = pd.DataFrame(components, columns=["PC1", "PC2"])
    pca_df["Segment"] = results_df["Segment"].values
    pca_df["Cluster"] = results_df["Cluster"].values
    pca_df["CustomerID"] = results_df["CustomerID"].values

    fig = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="Segment",
        symbol="Cluster",
        hover_data=["CustomerID", "Segment"],
        title=f"<b>2D PCA Cluster Visualization</b> (Var Explained: PC1={var_explained[0]*100:.1f}%, PC2={var_explained[1]*100:.1f}%)",
        color_discrete_sequence=COLORS,
        opacity=0.75
    )

    fig.update_layout(
        title_x=0.5,
        template="plotly_white",
        height=500,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig


def plot_segment_distribution(cluster_summary: pd.DataFrame) -> go.Figure:
    """
    Creates donut chart showing customer count distribution across segments.
    """
    fig = px.pie(
        cluster_summary,
        names="Segment",
        values="Customer_Count",
        title="<b>Customer Share by Segment</b>",
        hole=0.45,
        color_discrete_sequence=COLORS
    )
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(
        title_x=0.5,
        template="plotly_white",
        height=400,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig


def plot_segment_revenue(cluster_summary: pd.DataFrame) -> go.Figure:
    """
    Creates bar chart showing total revenue contribution by customer segment.
    """
    fig = px.bar(
        cluster_summary,
        x="Segment",
        y="Pct_Revenue",
        text="Pct_Revenue",
        color="Segment",
        title="<b>Revenue Contribution by Segment (%)</b>",
        color_discrete_sequence=COLORS
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        title_x=0.5,
        template="plotly_white",
        showlegend=False,
        height=400,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig


def plot_avg_rfm_by_segment(cluster_summary: pd.DataFrame) -> go.Figure:
    """
    Creates grouped bar charts comparing average Recency, Frequency, and Monetary across segments.
    """
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Avg Recency (Days)", "Avg Frequency (Orders)", "Avg Monetary ($)")
    )

    fig.add_trace(
        go.Bar(x=cluster_summary["Segment"], y=cluster_summary["Avg_Recency"], marker_color="#6366F1", name="Recency"),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(x=cluster_summary["Segment"], y=cluster_summary["Avg_Frequency"], marker_color="#10B981", name="Frequency"),
        row=1, col=2
    )
    fig.add_trace(
        go.Bar(x=cluster_summary["Segment"], y=cluster_summary["Avg_Monetary"], marker_color="#F59E0B", name="Monetary"),
        row=1, col=3
    )

    fig.update_layout(
        title_text="<b>Average RFM Profile by Customer Segment</b>",
        title_x=0.5,
        template="plotly_white",
        showlegend=False,
        height=400,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig
