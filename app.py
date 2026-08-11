import os
import json
import logging
import io
import pandas as pd
import numpy as np
import streamlit as st

from download_data import download_and_extract_data
from src.preprocessing import load_dataset, preprocess_data, DataPreprocessingError
from src.rfm import calculate_rfm, transform_log1p
from src.clustering import (
    scale_features, evaluate_clusters, recommend_k, train_kmeans,
    save_model_artifacts, load_model_artifacts
)
from src.segmentation import (
    interpret_clusters, get_segment_recommendations, get_segment_description
)
from src.prediction import InferencePipeline
from src.visualization import (
    plot_rfm_distributions, plot_rfm_boxplots, plot_correlation_heatmap,
    plot_elbow_and_silhouette, plot_pca_clusters, plot_segment_distribution,
    plot_segment_revenue, plot_avg_rfm_by_segment
)

# Set page layout and title
st.set_page_config(
    page_title="Customer Segmentation & RFM Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich modern aesthetics
st.markdown("""
<style>
    /* Metric Card Styling */
    .metric-card {
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        border-radius: 12px;
        padding: 20px;
        color: #ffffff;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        border: 1px solid #374151;
        margin-bottom: 15px;
    }
    .metric-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9ca3af;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #60a5fa;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #34d399;
        margin-top: 4px;
    }

    /* Gradient Header */
    .header-container {
        padding: 1.5rem 0rem 1rem 0rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid #e5e7eb;
    }
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #2563eb, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #6b7280;
    }
    
    /* Segment Badge Styling */
    .badge-vip { background-color: #fef3c7; color: #92400e; padding: 4px 10px; border-radius: 20px; font-weight: 600; }
    .badge-loyal { background-color: #d1fae5; color: #065f46; padding: 4px 10px; border-radius: 20px; font-weight: 600; }
    .badge-potential { background-color: #dbeafe; color: #1e40af; padding: 4px 10px; border-radius: 20px; font-weight: 600; }
    .badge-new { background-color: #e0e7ff; color: #3730a3; padding: 4px 10px; border-radius: 20px; font-weight: 600; }
    .badge-atrisk { background-color: #ffedd5; color: #9a3412; padding: 4px 10px; border-radius: 20px; font-weight: 600; }
    .badge-lost { background-color: #fee2e2; color: #991b1b; padding: 4px 10px; border-radius: 20px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading and preprocessing dataset...")
def load_and_preprocess_base_data():
    """
    Cached data loading and preprocessing. Dynamically resolves dataset path.
    """
    data_path = download_and_extract_data()
    raw_df = load_dataset(data_path)
    clean_df, prep_stats = preprocess_data(raw_df)
    rfm_df, ref_date = calculate_rfm(clean_df)
    return raw_df, clean_df, rfm_df, ref_date, prep_stats, data_path


@st.cache_resource(show_spinner="Loading trained ML model...")
def load_cached_model():
    """
    Cached model artifacts loader.
    """
    try:
        return load_model_artifacts("models")
    except FileNotFoundError:
        return None, None, None


def main():
    # Header
    st.markdown("""
    <div class="header-container">
        <div class="main-header">Customer Segmentation & RFM Analytics</div>
        <div class="sub-header">AI-Powered Customer Intelligence using RFM Features and K-Means Clustering</div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar Navigation & Setup
    st.sidebar.title("📌 Navigation & Settings")
    
    # 1. Check or trigger base data load
    try:
        raw_df, clean_df, rfm_df, ref_date, prep_stats, data_path = load_and_preprocess_base_data()
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        st.stop()

    # Load Model
    kmeans_model, scaler_model, metadata = load_cached_model()

    if kmeans_model is None or scaler_model is None:
        st.sidebar.warning("⚠️ No trained model found in `models/`. Automatically training model...")
        with st.spinner("Training initial model..."):
            rfm_log = transform_log1p(rfm_df)
            X_scaled, scaler_model = scale_features(rfm_log)
            eval_res = evaluate_clusters(X_scaled, k_min=2, k_max=10)
            k_rec = recommend_k(eval_res, default_k=4)
            kmeans_model, sil_score = train_kmeans(X_scaled, n_clusters=k_rec, random_state=42)
            cluster_summary, cluster_mapping = interpret_clusters(rfm_df, kmeans_model.labels_)
            
            metadata = {
                "model_version": "1.0.0",
                "training_date": pd.Timestamp.now().isoformat(),
                "dataset_file": os.path.basename(data_path),
                "raw_dataset_rows": len(raw_df),
                "clean_dataset_rows": len(clean_df),
                "number_of_customers": len(rfm_df),
                "reference_date": ref_date.strftime("%Y-%m-%d"),
                "number_of_clusters": k_rec,
                "silhouette_score": round(sil_score, 4),
                "features_used": ["Recency", "Frequency", "Monetary"],
                "preprocessing_steps": ["Log1p transformation", "StandardScaler"],
                "cluster_mapping": {str(k): v for k, v in cluster_mapping.items()},
                "cluster_summary": cluster_summary.to_dict(orient="records"),
                "evaluation_metrics": eval_res
            }
            save_model_artifacts(kmeans_model, scaler_model, metadata, models_dir="models")
            st.cache_resource.clear()

    # Perform clustering predictions on rfm_df
    rfm_log = transform_log1p(rfm_df)
    X_scaled, _ = scale_features(rfm_log, scaler=scaler_model)
    cluster_labels = kmeans_model.predict(X_scaled)
    
    results_df = rfm_df.copy()
    results_df["Cluster"] = cluster_labels
    
    cluster_mapping = metadata.get("cluster_mapping", {})
    cluster_mapping_int = {int(k): v for k, v in cluster_mapping.items()}
    
    if cluster_mapping_int:
        results_df["Segment"] = results_df["Cluster"].map(lambda c: cluster_mapping_int.get(int(c), f"Segment {c}"))
        cluster_summary, _ = interpret_clusters(rfm_df, cluster_labels)
        cluster_summary["Segment"] = cluster_summary["Cluster"].map(lambda c: cluster_mapping_int.get(int(c), f"Segment {c}"))
    else:
        cluster_summary, mapping = interpret_clusters(rfm_df, cluster_labels)
        results_df["Segment"] = results_df["Cluster"].map(mapping)

    # Sidebar Options
    nav_option = st.sidebar.radio(
        "Select Module:",
        [
            "📊 Overview Dashboard",
            "🎯 Customer Segments",
            "📈 RFM Analysis",
            "🔬 Cluster Tuning & PCA",
            "💡 Segment Profiles & Recommendations",
            "🔍 Customer Lookup",
            "📁 Customer Data Table",
            "📤 Batch Prediction (Upload File)"
        ]
    )

    st.sidebar.divider()
    st.sidebar.subheader("⚙️ Model Controls")
    
    current_k = metadata.get("number_of_clusters", 4)
    k_slider = st.sidebar.slider("Number of Clusters (K):", min_value=2, max_value=10, value=current_k)
    
    if st.sidebar.button("🔄 Retrain Model", use_container_width=True):
        with st.spinner(f"Retraining model with K={k_slider}..."):
            X_scaled_new, new_scaler = scale_features(rfm_log)
            eval_res = evaluate_clusters(X_scaled_new, k_min=2, k_max=10)
            new_kmeans, sil_score = train_kmeans(X_scaled_new, n_clusters=k_slider, random_state=42)
            c_summary, c_map = interpret_clusters(rfm_df, new_kmeans.labels_)
            
            new_metadata = {
                "model_version": "1.0.0",
                "training_date": pd.Timestamp.now().isoformat(),
                "dataset_file": os.path.basename(data_path),
                "raw_dataset_rows": len(raw_df),
                "clean_dataset_rows": len(clean_df),
                "number_of_customers": len(rfm_df),
                "reference_date": ref_date.strftime("%Y-%m-%d"),
                "number_of_clusters": k_slider,
                "silhouette_score": round(sil_score, 4),
                "features_used": ["Recency", "Frequency", "Monetary"],
                "preprocessing_steps": ["Log1p transformation", "StandardScaler"],
                "cluster_mapping": {str(k): v for k, v in c_map.items()},
                "cluster_summary": c_summary.to_dict(orient="records"),
                "evaluation_metrics": eval_res
            }
            save_model_artifacts(new_kmeans, new_scaler, new_metadata, models_dir="models")
            st.cache_resource.clear()
            st.cache_data.clear()
            st.success(f"Model successfully retrained with K={k_slider}! Reloading page...")
            st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("ℹ️ Dataset Status")
    st.sidebar.markdown(f"""
    - **Dataset File:** `{os.path.basename(data_path)}`
    - **Total Raw Rows:** `{len(raw_df):,}`
    - **Cleaned Rows:** `{len(clean_df):,}`
    - **Unique Customers:** `{len(rfm_df):,}`
    - **Silhouette Score:** `{metadata.get('silhouette_score', 'N/A')}`
    - **Reference Date:** `{metadata.get('reference_date', 'N/A')}`
    """)

    # NAVIGATION CONTROLS

    # 1. OVERVIEW DASHBOARD
    if nav_option == "📊 Overview Dashboard":
        st.subheader("Executive Overview & KPI Summary")
        
        total_customers = len(results_df)
        total_revenue = results_df["Monetary"].sum()
        avg_revenue = results_df["Monetary"].mean()
        avg_recency = results_df["Recency"].mean()
        avg_frequency = results_df["Frequency"].mean()
        num_segments = results_df["Segment"].nunique()

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Customers</div>
                <div class="metric-value">{total_customers:,}</div>
                <div class="metric-sub">Active Accounts</div>
            </div>
            """, unsafe_allow_html=True)
            
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Revenue</div>
                <div class="metric-value">${total_revenue:,.0f}</div>
                <div class="metric-sub">Gross Spend</div>
            </div>
            """, unsafe_allow_html=True)
            
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Avg Spend/User</div>
                <div class="metric-value">${avg_revenue:,.2f}</div>
                <div class="metric-sub">Lifetime Value</div>
            </div>
            """, unsafe_allow_html=True)
            
        with c4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Avg Recency</div>
                <div class="metric-value">{avg_recency:.1f} d</div>
                <div class="metric-sub">Days Since Purchase</div>
            </div>
            """, unsafe_allow_html=True)
            
        with c5:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Avg Frequency</div>
                <div class="metric-value">{avg_frequency:.1f}</div>
                <div class="metric-sub">Orders / Customer</div>
            </div>
            """, unsafe_allow_html=True)
            
        with c6:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Customer Segments</div>
                <div class="metric-value">{num_segments}</div>
                <div class="metric-sub">K-Means Clusters</div>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(plot_segment_distribution(cluster_summary), use_container_width=True)
        with col_b:
            st.plotly_chart(plot_segment_revenue(cluster_summary), use_container_width=True)

        st.plotly_chart(plot_avg_rfm_by_segment(cluster_summary), use_container_width=True)

    # 2. CUSTOMER SEGMENTS
    elif nav_option == "🎯 Customer Segments":
        st.subheader("Customer Segment Breakdown")
        
        col1, col2 = st.columns([1, 1])
        with col1:
            st.plotly_chart(plot_segment_distribution(cluster_summary), use_container_width=True)
        with col2:
            st.plotly_chart(plot_segment_revenue(cluster_summary), use_container_width=True)

        st.subheader("Segment Metric Summary")
        formatted_summary = cluster_summary.copy()
        formatted_summary["Avg_Recency"] = formatted_summary["Avg_Recency"].map("{:.1f} days".format)
        formatted_summary["Avg_Frequency"] = formatted_summary["Avg_Frequency"].map("{:.1f} orders".format)
        formatted_summary["Avg_Monetary"] = formatted_summary["Avg_Monetary"].map("${:,.2f}".format)
        formatted_summary["Pct_Customers"] = formatted_summary["Pct_Customers"].map("{:.2f}%".format)
        formatted_summary["Pct_Revenue"] = formatted_summary["Pct_Revenue"].map("{:.2f}%".format)

        st.dataframe(formatted_summary, use_container_width=True, hide_index=True)

    # 3. RFM ANALYSIS
    elif nav_option == "📈 RFM Analysis":
        st.subheader("Exploratory RFM Data Analysis")
        
        st.markdown("""
        > **Why Log Transformation?**
        > RFM features in raw transactional datasets exhibit strong positive skewness with long tails. 
        > Applying `np.log1p()` stabilizes feature variance, normalizes skewed distributions, and ensures fair distance computations in K-Means clustering.
        """)

        tab1, tab2, tab3 = st.tabs(["📊 Feature Distributions", "📦 Box Plots (Log Scale)", "🔥 Correlation Heatmap"])
        
        with tab1:
            st.plotly_chart(plot_rfm_distributions(rfm_df), use_container_width=True)
        with tab2:
            st.plotly_chart(plot_rfm_boxplots(rfm_df), use_container_width=True)
        with tab3:
            st.plotly_chart(plot_correlation_heatmap(rfm_df), use_container_width=True)

    # 4. CLUSTER TUNING & PCA
    elif nav_option == "🔬 Cluster Tuning & PCA":
        st.subheader("K-Means Model Evaluation & 2D PCA Visualization")
        
        eval_metrics = metadata.get("evaluation_metrics", {})
        if eval_metrics:
            eval_dict = {int(k): v for k, v in eval_metrics.items()}
            st.plotly_chart(plot_elbow_and_silhouette(eval_dict), use_container_width=True)
        
        st.divider()
        st.subheader("Principal Component Analysis (2D PCA) Cluster Map")
        st.markdown("PCA reduces the 3D log-scaled RFM feature space down to 2 principal components strictly for visual cluster verification.")
        
        st.plotly_chart(plot_pca_clusters(X_scaled, results_df), use_container_width=True)

    # 5. SEGMENT PROFILES & RECOMMENDATIONS
    elif nav_option == "💡 Segment Profiles & Recommendations":
        st.subheader("Customer Segment Profiles & Marketing Playbooks")
        
        available_segments = cluster_summary["Segment"].tolist()
        selected_segment = st.selectbox("Select Customer Segment:", available_segments)
        
        seg_data = cluster_summary[cluster_summary["Segment"] == selected_segment].iloc[0]
        
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Customer Count", f"{int(seg_data['Customer_Count']):,}")
        m2.metric("Customer Share", f"{seg_data['Pct_Customers']:.1f}%")
        m3.metric("Revenue Share", f"{seg_data['Pct_Revenue']:.1f}%")
        m4.metric("Avg Recency", f"{seg_data['Avg_Recency']:.1f} d")
        m5.metric("Avg Spend", f"${seg_data['Avg_Monetary']:,.2f}")

        st.divider()
        
        col_desc, col_rec = st.columns([1, 1])
        
        with col_desc:
            st.markdown("### 📋 Segment Profile & Characteristics")
            st.info(get_segment_description(selected_segment))
            st.markdown(f"""
            - **Average Order Frequency:** `{seg_data['Avg_Frequency']:.1f} orders`
            - **Average Recency Window:** `{seg_data['Avg_Recency']:.1f} days`
            - **Average Customer Spend:** `${seg_data['Avg_Monetary']:,.2f}`
            """)
            
        with col_rec:
            st.markdown("### 🚀 Actionable Marketing Strategies")
            recommendations = get_segment_recommendations(selected_segment)
            for rec in recommendations:
                st.markdown(f" - {rec}")

    # 6. CUSTOMER LOOKUP
    elif nav_option == "🔍 Customer Lookup":
        st.subheader("Individual Customer Lookup & Strategy")
        
        search_id = st.text_input("Enter Customer ID (e.g., 17850, 12583):", "").strip()
        
        if search_id:
            match = results_df[results_df["CustomerID"] == search_id]
            if not match.empty:
                cust = match.iloc[0]
                st.success(f"Customer `{search_id}` found!")
                
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Customer ID", str(cust["CustomerID"]))
                k2.metric("Assigned Segment", str(cust["Segment"]))
                k3.metric("Recency", f"{cust['Recency']} days")
                k4.metric("Frequency", f"{cust['Frequency']} orders")
                k5.metric("Monetary Spend", f"${cust['Monetary']:,.2f}")
                
                st.divider()
                st.markdown("### 💡 Recommended Next Best Action")
                recs = get_segment_recommendations(cust["Segment"])
                st.info(f"**Primary Action:** {recs[0]}")
                st.markdown("**Additional Recommended Actions:**")
                for r in recs[1:]:
                    st.markdown(f"- {r}")
            else:
                st.warning(f"No customer found with ID: `{search_id}`. Please verify CustomerID.")

    # 7. CUSTOMER DATA TABLE
    elif nav_option == "📁 Customer Data Table":
        st.subheader("Full Customer Dataset Table")
        
        # Filtering controls
        col_f1, col_f2 = st.columns([1, 2])
        with col_f1:
            segment_filter = st.multiselect("Filter by Segment:", options=results_df["Segment"].unique(), default=results_df["Segment"].unique())
        with col_f2:
            search_query = st.text_input("Search Customer ID:", "")
            
        filtered_df = results_df[results_df["Segment"].isin(segment_filter)]
        if search_query:
            filtered_df = filtered_df[filtered_df["CustomerID"].astype(str).str.contains(search_query)]
            
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)
        
        # CSV Export
        csv_buffer = io.BytesIO()
        filtered_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Download Filtered Customer Data (CSV)",
            data=csv_buffer.getvalue(),
            file_name="customer_segmentation_export.csv",
            mime="text/csv"
        )

    # 8. BATCH PREDICTION (UPLOAD FILE)
    elif nav_option == "📤 Batch Prediction (Upload File)":
        st.subheader("Batch Prediction on New Transaction Data")
        st.markdown("Upload a new `.xlsx` or `.csv` transaction dataset to automatically clean, calculate RFM, and segment customers using the pre-trained model.")
        
        uploaded_file = st.file_uploader("Upload Transaction File (.xlsx, .csv):", type=["xlsx", "csv"])
        
        if uploaded_file is not None:
            try:
                pipeline = InferencePipeline(models_dir="models")
                with st.spinner("Processing transaction file & predicting segments..."):
                    pred_df, cluster_sum, prep_stats = pipeline.predict(uploaded_file)
                    
                st.success("Batch Prediction Completed Successfully!")
                
                st.markdown("### Preprocessing Summary")
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Initial Rows", f"{prep_stats['initial_rows']:,}")
                p2.metric("Clean Rows", f"{prep_stats['final_rows']:,}")
                p3.metric("Total Customers", f"{len(pred_df):,}")
                p4.metric("Rows Filtered", f"{prep_stats['total_removed']:,}")
                
                st.divider()
                st.markdown("### Predicted Segment Distribution")
                st.plotly_chart(plot_segment_distribution(cluster_sum), use_container_width=True)
                
                st.subheader("Predicted Customer Data")
                st.dataframe(pred_df, use_container_width=True, hide_index=True)
                
                # CSV Export
                out_csv = pred_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Predicted Customer Segments (CSV)",
                    data=out_csv,
                    file_name="predicted_customer_segments.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"Failed to process uploaded file: {e}")


if __name__ == "__main__":
    main()
