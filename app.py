import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
import plotly.express as px

st.title("Customer Segmentation Dashboard")

st.write("Upload your Excel file to analyze customers")

# Upload file
uploaded_file = st.file_uploader("Upload Excel File", type=["xlsx"])

if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)

    st.subheader("Data Preview")
    st.write(df.head())

    # Select columns
    columns = st.multiselect("Select columns for clustering", df.columns)

    if len(columns) >= 2:
        X = df[columns]

        # Choose clusters
        k = st.slider("Select number of clusters", 2, 10, 3)

        model = KMeans(n_clusters=k, n_init=10)
        df["Cluster"] = model.fit_predict(X)
        

        st.subheader("Clustered Data")
        st.write(df)

        # 🔥 INTERACTIVE GRAPH
        st.subheader("Cluster Visualization")
        fig = px.scatter(
            df,
            x=columns[0],
            y=columns[1],
            color=df["Cluster"].astype(str),
            title="Customer Segments"
        )
        st.plotly_chart(fig)

        # 🔥 CUSTOMER LABELS
        st.subheader("Customer Segments Info")

        cluster_summary = df.groupby("Cluster")[columns].mean()

        for i in cluster_summary.index:
            st.write(f"Cluster {i}:")
            st.write(cluster_summary.loc[i])

        # 🔥 INSIGHTS
        st.subheader("Insights")

        st.write("👉 Higher values = High-value customers")
        st.write("👉 Lower values = Low-value customers")
        st.write("👉 Businesses can target high-value groups for profit")