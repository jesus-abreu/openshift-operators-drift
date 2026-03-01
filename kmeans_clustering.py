# ================================================================
# 🔎 K-MEANS CLUSTERING ON LATENT FEATURES MODULE
# Jesus Natividad Rodriguez A, Nov 8th, 2025
# kmeans_clustering.py
# ================================================================
# Uses latent features + reconstruction error to find optimal K
# ================================================================
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def run_kmeans(ae_features, latent_dim):

    # ------------------------------------------------------------
    # 🔧 Handle tuple return (latent_df, reconstruction_error)
    # ------------------------------------------------------------
    if isinstance(ae_features, tuple):
        ae_features = ae_features[0]  # assume first element is DataFrame

    if not isinstance(ae_features, pd.DataFrame):
        raise TypeError("ae_features must be a pandas DataFrame.")

    # ------------------------------------------------------------
    # 🔎 Validate latent columns
    # ------------------------------------------------------------
    latent_cols = [f"latent_{i}" for i in range(latent_dim)]

    missing_cols = [c for c in latent_cols if c not in ae_features.columns]
    if missing_cols:
        raise ValueError(f"Missing latent columns: {missing_cols}")

    # If reconstruction_error exists use it, otherwise cluster only on latent space
    if "reconstruction_error" in ae_features.columns:
        feature_cols = latent_cols + ["reconstruction_error"]
    else:
        print("⚠ reconstruction_error column missing. Clustering only on latent space.")
        feature_cols = latent_cols

    X = ae_features[feature_cols].values

    # ------------------------------------------------------------
    # 🔍 K Search
    # ------------------------------------------------------------
    Ks = range(2, min(10, len(X)))
    inertias, silhouettes, models = [], [], []

    for k in Ks:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)

        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X, labels))
        models.append(kmeans)

    # ------------------------------------------------------------
    # 📊 Results Table
    # ------------------------------------------------------------
    k_table = pd.DataFrame({
        "K (clusters)": list(Ks),
        "Inertia (WCSS)": inertias,
        "Silhouette Score": silhouettes
    })

    best_k_idx = np.argmax(k_table["Silhouette Score"])
    best_k = k_table.loc[best_k_idx, "K (clusters)"]
    best_model = models[best_k_idx]
    best_labels = best_model.labels_

    print("\nSilhouette and Inertia Results for Different K:")
    print(k_table)

    print(
        f"\nBest K by Silhouette Score: {best_k} "
        f"(score = {k_table.loc[best_k_idx, 'Silhouette Score']:.3f})"
    )

    # ------------------------------------------------------------
    # 📈 Plot
    # ------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(7, 5))

    ax1.plot(Ks, inertias, "o-", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Inertia (lower is better)")

    ax2 = ax1.twinx()
    ax2.plot(Ks, silhouettes, "s-", label="Silhouette (higher is better)")
    ax2.set_ylabel("Silhouette Score")

    plt.title("Elbow & Silhouette Analysis for KMeans")
    fig.tight_layout()
    plt.show()

    return best_k, k_table, best_labels