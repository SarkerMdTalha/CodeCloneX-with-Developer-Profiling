import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, Birch
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# -------------------------
# Load dataset
# -------------------------
df = pd.read_csv("developer_stylometry.csv")

# Pick relevant stylometry features
features = [
    "num_functions", "num_classes", "unique_identifiers",
    "string_literal_count", "operator_count", "comment_ratio",
    "avg_line_length", "avg_func_length", "blank_line_ratio", "digit_ratio"
]

X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------
# Function to evaluate clustering
# -------------------------
results = {}

def evaluate_clustering(X, labels, model_name):
    if len(set(labels)) > 1:
        silhouette = silhouette_score(X, labels)
        calinski = calinski_harabasz_score(X, labels)
        davies = davies_bouldin_score(X, labels)
        print(f"\n {model_name} Results:")
        print(f"Silhouette Score       : {silhouette:.3f}")
        print(f"Calinski-Harabasz Index: {calinski:.3f}")
        print(f"Davies-Bouldin Score   : {davies:.3f}")
        results[model_name] = {
            "silhouette": silhouette,
            "calinski": calinski,
            "davies": davies
        }
    else:
        print(f"\n {model_name} Results: Only one cluster found, skipping evaluation.")
        results[model_name] = {"silhouette": -1, "calinski": -1, "davies": float("inf")}

# -------------------------
# 1. KMeans (find best k using silhouette)
# -------------------------
print("\n===== KMEANS CLUSTERING =====")
best_k = None
best_silhouette = -1
for k in range(2, 6):  # try between 2 and 5 clusters
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    silhouette = silhouette_score(X_scaled, labels)
    print(f"k={k}, Silhouette={silhouette:.3f}")
    if silhouette > best_silhouette:
        best_silhouette = silhouette
        best_k = k
# Final KMeans with best k
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["KMeans_cluster"] = kmeans.fit_predict(X_scaled)
evaluate_clustering(X_scaled, df["KMeans_cluster"], f"KMeans (k={best_k})")

# -------------------------
# 2. Agglomerative Clustering
# -------------------------
print("\n===== AGGLOMERATIVE CLUSTERING =====")
agg = AgglomerativeClustering(n_clusters=best_k)
df["Agg_cluster"] = agg.fit_predict(X_scaled)
evaluate_clustering(X_scaled, df["Agg_cluster"], "Agglomerative")

# -------------------------
# 3. Birch Clustering
# -------------------------
print("\n===== BIRCH CLUSTERING =====")
birch = Birch(n_clusters=best_k)
df["Birch_cluster"] = birch.fit_predict(X_scaled)
evaluate_clustering(X_scaled, df["Birch_cluster"], "Birch")

# -------------------------
# Identify Best Model
# -------------------------
def choose_best_model(results):
    scores = []
    for model, vals in results.items():
        score = vals["silhouette"] + (vals["calinski"] / 1000) - vals["davies"]
        scores.append((model, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    best_model, best_score = scores[0]
    print("\n===== BEST MODEL SELECTION =====")
    for m, s in scores:
        print(f"{m:20s} -> Score: {s:.3f}")
    print(f"\n Best Model: {best_model} (score {best_score:.3f})")
    return best_model

best_model = choose_best_model(results)

# -------------------------
# Label clusters meaningfully (based on KMeans averages)
# -------------------------
cluster_means = df.groupby("KMeans_cluster")[features].mean()

labels_map = {}
for cluster_id, row in cluster_means.iterrows():
    if row["num_functions"] > 5 and row["comment_ratio"] > 0.1:
        labels_map[cluster_id] = "Long Code Writer"
    elif row["num_functions"] <= 3 and row["comment_ratio"] <= 0.05:
        labels_map[cluster_id] = "Short Code Writer"
    else:
        labels_map[cluster_id] = "Balanced Coder"

df["KMeans_cluster_label"] = df["KMeans_cluster"].map(labels_map)

# -------------------------
# 2D Visualization (PCA for KMeans only)
# -------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=df["KMeans_cluster"], cmap="tab10", s=50)
plt.title("KMeans Clustering of Developers (PCA Projection)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(label="Cluster")
plt.show()
