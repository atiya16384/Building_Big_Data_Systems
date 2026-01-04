import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


# Load and Prepare Data
df = pd.read_csv("task_usage_full.csv", header=None)

df.columns = [
    "start_time", "end_time", "job_id", "task_index", "machine_id", "mean_cpu_usage_rate",
    "canonical_memory_usage", "assigned_memory_usage", "unmapped_page_cache_memory",
    "total_page_cache_memory", "max_memory_usage", "mean_disk_io_time",
    "mean_local_disk_space_used", "max_cpu_usage", "max_disk_io_time",
    "cycles_per_instruction", "memory_accesses_per_instruction", "sample_portion",
    "aggregation_type", "processid"
]

df = df.drop(columns=["job_id", "task_index", "machine_id", "processid", "mean_cpu_usage_rate"])


# Step 1: Feature Selection (PCA)
numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
df_numeric = df[numeric_features].dropna()

# Scale numeric data
scaler_all = RobustScaler()
df_scaled_all = scaler_all.fit_transform(df_numeric)

# PCA to rank feature importance
pca_full = PCA(n_components=2, whiten=True, random_state=42)
pca_full.fit(df_scaled_all)

# Rank features based on contribution to PC1 & PC2
loadings = pd.DataFrame(np.abs(pca_full.components_.T), columns=["PC1", "PC2"], index=numeric_features)
loadings["mean_contrib"] = loadings.mean(axis=1)
top_features = loadings.sort_values("mean_contrib", ascending=False).head(5).index.tolist()

print("Top 5 features selected based on PCA loadings:")
print(top_features)


# Step 2: Data Preparation with Top Features
df_selected = df[top_features].dropna()

# Outlier removal function
def remove_outliers(df, features):
    Q1 = df[features].quantile(0.25)
    Q3 = df[features].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[~((df[features] < lower_bound) | (df[features] > upper_bound)).any(axis=1)]

df_filtered = remove_outliers(df_selected, top_features)
print(f"Dataset reduced from {df_selected.shape[0]} to {df_filtered.shape[0]} rows after outlier removal.")

# Sample 10,000 rows for clustering
df_sample = df_filtered.sample(n=min(10000, len(df_filtered)), random_state=42)

# Step 3: Scaling + PCA for Visualization
scaler = RobustScaler()
df_scaled = scaler.fit_transform(df_sample)

pca = PCA(n_components=2, whiten=True, random_state=42)
df_pca = pca.fit_transform(df_scaled)


# Step 4: Finding the Optimal k for K-Means
inertia = []
silhouette_scores = []
k_values = range(3, 8)

for k in k_values:
    kmeans = KMeans(n_clusters=k, init="k-means++", n_init=100, max_iter=2000, random_state=42)
    cluster_labels = kmeans.fit_predict(df_pca)
    inertia.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(df_pca, cluster_labels))

# Print silhouette scores
print("\nSilhouette Scores by Number of Clusters:")
for k, score in zip(k_values, silhouette_scores):
    print(f"k = {k}: Silhouette Score = {score:.4f}")


# Step 5: Visualize Elbow Method & Silhouette
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(k_values, inertia, "bo-", label="Inertia (Elbow)")
ax1.set_xlabel("Number of Clusters (k)")
ax1.set_ylabel("Inertia", color="b")
ax1.tick_params(axis="y", labelcolor="b")
ax1.set_title("Elbow Method & Silhouette Score")

ax2 = ax1.twinx()
ax2.plot(k_values, silhouette_scores, "ro-", label="Silhouette Score")
ax2.set_ylabel("Silhouette Score", color="r")
ax2.tick_params(axis="y", labelcolor="r")
fig.tight_layout()
plt.show()


# Step 6: Final KMeans Clustering
best_k = k_values[np.argmax(silhouette_scores)]
print(f"\nOptimal number of clusters: {best_k}")

kmeans = KMeans(n_clusters=best_k, init="k-means++", n_init=100, max_iter=3000, random_state=42)
df_sample["Cluster"] = kmeans.fit_predict(df_pca)


# Step 7: Decision Boundary Visualization
x_min, x_max = df_pca[:, 0].min() - 1, df_pca[:, 0].max() + 1
y_min, y_max = df_pca[:, 1].min() - 1, df_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500), np.linspace(y_min, y_max, 500))
Z = kmeans.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(10, 7))
plt.contour(xx, yy, Z, levels=best_k, alpha=0.8, colors="black", linewidths=1)
plt.scatter(df_pca[:, 0], df_pca[:, 1], c=df_sample["Cluster"], cmap="viridis", alpha=0.9, edgecolors="white", s=45, marker='o')
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("Optimized 2D K-Means Clustering with PCA & Decision Boundaries")
plt.colorbar(label="Cluster")
plt.grid(False)
plt.tight_layout()
plt.show()

# Step 8: Save and Summarize Results
df_sample.to_csv("optimized_clustered_task_usage_sample.csv", index=False)
print("\nClustering complete! Saved as optimized_clustered_task_usage_sample.csv.")

cluster_summary = df_sample.groupby("Cluster")[top_features].mean()
print("\nCluster Summary:")
print(cluster_summary)
