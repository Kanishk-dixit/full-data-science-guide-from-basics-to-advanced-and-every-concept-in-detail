"""
Machine Learning - Unsupervised Learning
=========================================
Clustering, dimensionality reduction, and anomaly detection.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons, load_digits
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. K-MEANS CLUSTERING
# ============================================================================

def kmeans_clustering_example():
    """K-Means clustering demonstration"""
    print("\n1. K-MEANS CLUSTERING")
    print("-" * 60)
    
    # Generate sample data
    X, y_true = make_blobs(n_samples=300, centers=4, n_features=2,
                           cluster_std=0.60, random_state=42)
    
    # Apply K-Means
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    y_pred = kmeans.fit_predict(X)
    
    # Evaluate
    silhouette = silhouette_score(X, y_pred)
    davies_bouldin = davies_bouldin_score(X, y_pred)
    
    print(f"Silhouette Score: {silhouette:.4f} (higher is better, range: -1 to 1)")
    print(f"Davies-Bouldin Score: {davies_bouldin:.4f} (lower is better)")
    print(f"\nCluster centers:\n{kmeans.cluster_centers_}")
    print(f"Inertia (within-cluster sum of squares): {kmeans.inertia_:.2f}")
    
    # Elbow method to find optimal k
    print("\nElbow Method - Finding optimal number of clusters:")
    inertias = []
    K_range = range(2, 11)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
    
    print("K | Inertia")
    print("-" * 20)
    for k, inertia in zip(K_range, inertias):
        print(f"{k} | {inertia:.2f}")


# ============================================================================
# 2. DBSCAN - DENSITY-BASED CLUSTERING
# ============================================================================

def dbscan_clustering_example():
    """DBSCAN clustering for non-spherical clusters"""
    print("\n2. DBSCAN CLUSTERING")
    print("-" * 60)
    
    # Generate non-spherical data
    X, _ = make_moons(n_samples=300, noise=0.05, random_state=42)
    
    # Apply DBSCAN
    dbscan = DBSCAN(eps=0.2, min_samples=5)
    y_pred = dbscan.fit_predict(X)
    
    # Count clusters (excluding noise points labeled as -1)
    n_clusters = len(set(y_pred)) - (1 if -1 in y_pred else 0)
    n_noise = list(y_pred).count(-1)
    
    print(f"Number of clusters: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    print(f"Cluster labels: {set(y_pred)}")
    
    print("\n✅ DBSCAN advantages:")
    print("  - Finds arbitrarily shaped clusters")
    print("  - Identifies outliers as noise")
    print("  - No need to specify number of clusters")
    
    print("\n⚠️  DBSCAN parameters:")
    print("  - eps: Maximum distance between two samples")
    print("  - min_samples: Minimum samples in a neighborhood")


# ============================================================================
# 3. HIERARCHICAL CLUSTERING
# ============================================================================

def hierarchical_clustering_example():
    """Hierarchical clustering demonstration"""
    print("\n3. HIERARCHICAL CLUSTERING")
    print("-" * 60)
    
    # Generate sample data
    X, _ = make_blobs(n_samples=100, centers=3, n_features=2, random_state=42)
    
    # Apply Agglomerative Clustering
    for linkage in ['ward', 'complete', 'average']:
        agg = AgglomerativeClustering(n_clusters=3, linkage=linkage)
        y_pred = agg.fit_predict(X)
        silhouette = silhouette_score(X, y_pred)
        print(f"{linkage.capitalize()} linkage - Silhouette: {silhouette:.4f}")
    
    print("\nLinkage methods:")
    print("  - Ward: Minimizes variance within clusters (most common)")
    print("  - Complete: Maximum distance between clusters")
    print("  - Average: Average distance between clusters")
    print("  - Single: Minimum distance between clusters")


# ============================================================================
# 4. PCA - DIMENSIONALITY REDUCTION
# ============================================================================

def pca_example():
    """Principal Component Analysis"""
    print("\n4. PCA - DIMENSIONALITY REDUCTION")
    print("-" * 60)
    
    # Load high-dimensional data
    digits = load_digits()
    X = digits.data  # 64 features (8x8 images)
    y = digits.target
    
    print(f"Original shape: {X.shape}")
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply PCA
    pca = PCA(n_components=0.95)  # Keep 95% of variance
    X_pca = pca.fit_transform(X_scaled)
    
    print(f"Reduced shape: {X_pca.shape}")
    print(f"Number of components: {pca.n_components_}")
    print(f"Explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")
    
    # Show variance explained by each component
    print("\nVariance explained by first 10 components:")
    for i, var in enumerate(pca.explained_variance_ratio_[:10], 1):
        print(f"PC{i}: {var:.4f} ({var*100:.2f}%)")
    
    print("\n✅ PCA use cases:")
    print("  - Reduce dimensionality")
    print("  - Visualization (reduce to 2D/3D)")
    print("  - Remove noise")
    print("  - Speed up training")


# ============================================================================
# 5. t-SNE - VISUALIZATION
# ============================================================================

def tsne_example():
    """t-SNE for visualization"""
    print("\n5. t-SNE - VISUALIZATION")
    print("-" * 60)
    
    # Load data
    digits = load_digits()
    X = digits.data[:500]  # Use subset for speed
    y = digits.target[:500]
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply t-SNE
    print("Running t-SNE (this may take a moment)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X_scaled)
    
    print(f"Original shape: {X.shape}")
    print(f"t-SNE shape: {X_tsne.shape}")
    
    print("\n✅ t-SNE vs PCA:")
    print("  PCA: Linear, fast, preserves global structure")
    print("  t-SNE: Non-linear, slower, preserves local structure")
    print("\n⚠️  t-SNE is for visualization only, not for preprocessing!")


# ============================================================================
# 6. ANOMALY DETECTION
# ============================================================================

def anomaly_detection_example():
    """Anomaly detection using Isolation Forest"""
    print("\n6. ANOMALY DETECTION")
    print("-" * 60)
    
    from sklearn.ensemble import IsolationForest
    
    # Generate normal data with some outliers
    np.random.seed(42)
    X_normal = np.random.randn(300, 2)
    X_outliers = np.random.uniform(low=-4, high=4, size=(20, 2))
    X = np.vstack([X_normal, X_outliers])
    
    # Apply Isolation Forest
    iso_forest = IsolationForest(contamination=0.1, random_state=42)
    y_pred = iso_forest.fit_predict(X)
    
    # Count anomalies
    n_anomalies = list(y_pred).count(-1)
    n_normal = list(y_pred).count(1)
    
    print(f"Normal points: {n_normal}")
    print(f"Anomalies detected: {n_anomalies}")
    print(f"Anomaly rate: {n_anomalies/len(X)*100:.2f}%")
    
    print("\n✅ Anomaly detection methods:")
    print("  - Isolation Forest: Fast, works well with high dimensions")
    print("  - One-Class SVM: Good for small datasets")
    print("  - Local Outlier Factor: Density-based")
    print("  - Autoencoders: Deep learning approach")


# ============================================================================
# 7. CLUSTERING EVALUATION
# ============================================================================

def clustering_evaluation():
    """Evaluate clustering quality"""
    print("\n7. CLUSTERING EVALUATION METRICS")
    print("-" * 60)
    
    X, y_true = make_blobs(n_samples=300, centers=4, random_state=42)
    
    # Try different number of clusters
    print("\nEvaluating different numbers of clusters:")
    print("K | Silhouette | Davies-Bouldin | Inertia")
    print("-" * 50)
    
    for k in range(2, 7):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        y_pred = kmeans.fit_predict(X)
        
        silhouette = silhouette_score(X, y_pred)
        davies_bouldin = davies_bouldin_score(X, y_pred)
        inertia = kmeans.inertia_
        
        print(f"{k} | {silhouette:.4f} | {davies_bouldin:.4f} | {inertia:.2f}")
    
    print("\nMetric interpretation:")
    print("  Silhouette Score: [-1, 1], higher is better")
    print("    > 0.7: Strong structure")
    print("    > 0.5: Reasonable structure")
    print("    < 0.25: Weak structure")
    print("\n  Davies-Bouldin Index: [0, ∞), lower is better")
    print("    Values close to 0 indicate better clustering")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("UNSUPERVISED LEARNING")
    print("=" * 80)
    
    kmeans_clustering_example()
    dbscan_clustering_example()
    hierarchical_clustering_example()
    pca_example()
    tsne_example()
    anomaly_detection_example()
    clustering_evaluation()
    
    print("\n" + "=" * 80)
    print("ALGORITHM SELECTION GUIDE:")
    print("=" * 80)
    print("""
    CLUSTERING:
    - K-Means: Fast, spherical clusters, need to specify k
    - DBSCAN: Arbitrary shapes, finds outliers, no need for k
    - Hierarchical: Creates dendrogram, good for small datasets
    
    DIMENSIONALITY REDUCTION:
    - PCA: Fast, linear, interpretable components
    - t-SNE: Visualization only, preserves local structure
    - UMAP: Faster than t-SNE, preserves global structure
    
    ANOMALY DETECTION:
    - Isolation Forest: Fast, high-dimensional data
    - One-Class SVM: Small datasets, clear boundary
    - LOF: Density-based, local anomalies
    
    WHEN TO USE UNSUPERVISED LEARNING:
    ✅ No labeled data available
    ✅ Exploratory data analysis
    ✅ Customer segmentation
    ✅ Anomaly detection
    ✅ Data compression
    ✅ Feature extraction
    """)
