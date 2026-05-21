# -*- coding: utf-8 -*-
"""
train_models.py

This script processes the raw bank transactions data, fits the scaling and
preprocessing transformers, runs multiple unsupervised ML algorithms (K-Means,
DBSCAN, Hierarchical Clustering, and Isolation Forest), evaluates their performance,
and serializes all trained models and meta-parameters.
"""

import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.cluster.hierarchy import linkage

from preprocess import clean_data, engineer_features, build_feature_matrix

def main():

    
    script_dir = os.path.dirname(os.path.abspath(__file__))  
    project_root = os.path.dirname(script_dir)  
    
    raw_data_path = os.path.join(project_root, "data/raw/bank_transactions.csv")
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)
    
    if not os.path.exists(raw_data_path):
        # Fallback if raw file is in root
        if os.path.exists(os.path.join(project_root, "bank_transactions.csv")):
            raw_data_path = os.path.join(project_root, "bank_transactions.csv")
        else:
            raise FileNotFoundError(f"Cannot find bank_transactions.csv. Please ensure it's in the workspace.")
            
    print(f"Loading raw transaction data from: {raw_data_path}")
    df_raw = pd.read_csv(raw_data_path)
    print(f"Loaded {len(df_raw)} raw rows with {len(df_raw.columns)} columns.")
    
    # 1. Clean Data
    print("\n[Step 1/7] Cleaning dirty data & handling missing values...")
    df_clean, medians_dict = clean_data(df_raw, is_training=True)
    print(f"Cleaned dataset has {len(df_clean)} rows (dropped duplicates).")
    print(f"Computed medians for imputation: {medians_dict}")
    
    # 2. Feature Engineering
    print("\n[Step 2/7] Engineering AML ratios, log transforms, and time flags...")
    df_engineered = engineer_features(df_clean)
    
    # 3. Build Feature Matrix & One-Hot Encode Categoricals
    print("\n[Step 3/7] Creating OHE feature matrix for modeling...")
    X, categories_dict = build_feature_matrix(df_engineered, is_training=True)
    print(f"Final feature matrix shape: {X.shape}")
    
    # Save preprocessing metadata for serving/inference
    meta_path = os.path.join(models_dir, "preprocess_meta.joblib")
    joblib.dump({
        'medians_dict': medians_dict,
        'categories_dict': categories_dict,
        'feature_columns': list(X.columns)
    }, meta_path)
    print(f"Saved preprocessing metadata to: {meta_path}")
    
    # 4. Feature Scaling (Mandatory for distance-based models)
    print("\n[Step 4/7] Scaling numeric features with StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save Scaler
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"StandardScaler fit complete. Saved to: {scaler_path}")
    
    # 5. Dimensionality Reduction (PCA)
    print("\n[Step 5/7] Running Principal Component Analysis (PCA)...")
    # Keep components that explain 85% of variance
    pca = PCA(n_components=0.85, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    n_components = pca.n_components_
    explained_variance = float(np.sum(pca.explained_variance_ratio_))
    print(f"PCA reduced dimensions from {X.shape[1]} to {n_components} components.")
    print(f"Cumulative Explained Variance: {explained_variance:.2%}")
    
    # Save PCA
    pca_path = os.path.join(models_dir, "pca.pkl")
    joblib.dump(pca, pca_path)
    print(f"PCA saved to: {pca_path}")
    
    # 6. ML Model Suite & Evaluation
    print("\n[Step 6/7] Training clustering models & evaluating metrics...")
    
    # K-Means Elbow / Silhouette analysis
    inertias = []
    silhouettes = []
    davies_bouldins = []
    k_range = list(range(2, 11))
    
    print("Sweeping K-Means hyperparameter K from 2 to 10...")
    for k in k_range:
        # Use PCA features for clustering as recommended to reduce dimensionality curse
        km_test = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        labels_test = km_test.fit_predict(X_pca)
        
        inertia = float(km_test.inertia_)
        sil = float(silhouette_score(X_pca, labels_test))
        db = float(davies_bouldin_score(X_pca, labels_test))
        
        inertias.append(inertia)
        silhouettes.append(sil)
        davies_bouldins.append(db)
        print(f"  K = {k} | Inertia: {inertia:.1f} | Silhouette Score: {sil:.3f} | Davies-Bouldin: {db:.3f}")
        
    # Automatic selection of K based on silhouette peak
    best_k_idx = np.argmax(silhouettes)
    best_k = int(k_range[best_k_idx])
    # Let's override to K=5 if it provides robust interpretable clusters or use the mathematical best.
    # Typically 5 clusters are very interpretable for AML. We'll use best_k.
    print(f"Optimal K-Means cluster count selected mathematically: K = {best_k}")
    
    # Train final K-Means
    print(f"Fitting final K-Means model with K={best_k}...")
    kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=20, max_iter=500)
    df_clean['cluster_kmeans'] = kmeans_final.fit_predict(X_pca)
    
    # Compute metrics for final K-Means
    final_sil = float(silhouette_score(X_pca, df_clean['cluster_kmeans']))
    final_db = float(davies_bouldin_score(X_pca, df_clean['cluster_kmeans']))
    final_ch = float(calinski_harabasz_score(X_pca, df_clean['cluster_kmeans']))
    
    print(f"  Final K-Means Silhouette Score: {final_sil:.4f}")
    print(f"  Final K-Means Davies-Bouldin Index: {final_db:.4f}")
    
    kmeans_path = os.path.join(models_dir, "kmeans.pkl")
    joblib.dump(kmeans_final, kmeans_path)
    print(f"Fitted K-Means model saved to: {kmeans_path}")
    
    # Profile K-Means Clusters
    print("Profiling K-Means clusters to generate human-readable fingerprints...")
    # Add engineered features back for detailed business profiling
    df_profiles = df_clean.copy()
    df_profiles['amount_vs_avg_ratio'] = df_engineered['amount_vs_avg_ratio']
    df_profiles['amount_to_balance_ratio'] = df_engineered['amount_to_balance_ratio']
    df_profiles['velocity_spike_ratio'] = df_engineered['velocity_spike_ratio']
    df_profiles['counterparty_diversity'] = df_engineered['counterparty_diversity']
    df_profiles['max_to_avg_ratio'] = df_engineered['max_to_avg_ratio']
    
    cluster_profiles = df_profiles.groupby('cluster_kmeans').agg({
        'txn_amount': ['mean', 'median', 'max', 'count'],
        'txn_count_7d': 'mean',
        'is_high_risk_country': 'mean',
        'cross_border_ratio_30d': 'mean',
        'structuring_flag': 'mean',
        'kyc_risk_score': 'mean',
        'unique_counterparties_30d': 'mean',
        'amount_vs_avg_ratio': 'mean',
        'velocity_spike_ratio': 'mean',
        'account_balance': 'mean',
        'customer_age': 'mean',
        'account_age_months': 'mean'
    }).round(3)
    
    # Flatten multi-index columns
    cluster_profiles.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in cluster_profiles.columns]
    
    # Assign semantic labels based on cluster profile characteristics
    cluster_labels = {}
    for cluster_id, row in cluster_profiles.iterrows():
        # Heuristics based on data profile
        count = row['txn_amount_count']
        mean_amt = row['txn_amount_mean']
        structuring = row['structuring_flag_mean']
        high_risk_country = row['is_high_risk_country_mean']
        velocity_spike = row['velocity_spike_ratio_mean']
        avg_age = row['customer_age_mean']
        
        if structuring > 0.4 or (mean_amt > 8000 and high_risk_country > 0.4):
            label = "Pattern A: High-Risk Structuring Wires"
        elif velocity_spike > 2.5 or row['txn_count_7d_mean'] > 18:
            label = "Pattern B: Velocity Spike / Account Takeover"
        elif mean_amt > 20000 and row['amount_vs_avg_ratio_mean'] > 4.0:
            label = "Pattern C: High-Value Layering Transfers"
        elif mean_amt < 400 and avg_age < 26:
            label = "Normal: Low-Value Student/Retail Accounts"
        elif mean_amt > 2000 and row['account_balance_mean'] > 80000:
            label = "Normal: High-Value Business/Wealth Operations"
        else:
            label = f"Normal: General Checking/Retail Transactions (Cluster {cluster_id})"
            
        cluster_labels[int(cluster_id)] = label
        
    cluster_profiles['cluster_label'] = cluster_profiles.index.map(cluster_labels)
    profiles_path = os.path.join(models_dir, "cluster_profiles.csv")
    cluster_profiles.to_csv(profiles_path)
    print(f"Cluster profiles generated and saved to: {profiles_path}")
    print(cluster_profiles[['txn_amount_count', 'txn_amount_mean', 'structuring_flag_mean', 'cluster_label']])
    
    # DBSCAN clustering (for density-based outlier/noise detection)
    print("\nRunning DBSCAN density clustering...")
    dbscan = DBSCAN(eps=2.5, min_samples=15, metric='euclidean')
    dbscan_labels = dbscan.fit_predict(X_scaled)
    n_db_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    n_db_noise = (dbscan_labels == -1).sum()
    db_noise_pct = float(n_db_noise / len(X_scaled))
    print(f"  DBSCAN found {n_db_clusters} clusters and {n_db_noise} noise points ({db_noise_pct:.2%}).")
    
    # Isolation Forest (Anomaly scoring complement)
    print("\nFitting Isolation Forest anomaly detector...")
    # Set contamination to ~3% matching synthetic pattern rates
    iso_forest = IsolationForest(n_estimators=200, contamination=0.03, random_state=42)
    iso_labels = iso_forest.fit_predict(X_scaled) # -1 = anomaly, 1 = normal
    
    iso_path = os.path.join(models_dir, "isolation_forest.pkl")
    joblib.dump(iso_forest, iso_path)
    print(f"Fitted Isolation Forest saved to: {iso_path}")
    
    # Check overlap between DBSCAN noise points and Isolation Forest anomalies
    dbscan_anoms = (dbscan_labels == -1)
    iso_anoms = (iso_labels == -1)
    overlap = np.logical_and(dbscan_anoms, iso_anoms).sum()
    print(f"  Overlap consensus: {overlap} transactions flagged by BOTH DBSCAN & Isolation Forest.")
    
    # Hierarchical Clustering Linkage Matrix (for Frontend Dendrogram)
    print("\nRunning linkage for Hierarchical clustering sample dendrogram...")
    # Take a sample of 300 points for a readable dendrogram
    np.random.seed(42)
    sample_idx = np.random.choice(len(X_scaled), min(300, len(X_scaled)), replace=False)
    Z = linkage(X_scaled[sample_idx], method='ward')
    # Convert linkage matrix to nested list for json serialization
    linkage_matrix = Z.tolist()
    
    # 7. Compile and save evaluation metrics JSON
    print("\n[Step 7/7] Compiling evaluation metrics for frontend...")
    eval_metrics = {
        'explained_variance': float(explained_variance),
        'pca_components': int(n_components),
        'kmeans_k_range': [int(k) for k in k_range],
        'kmeans_inertias': [float(x) for x in inertias],
        'kmeans_silhouettes': [float(x) for x in silhouettes],
        'kmeans_davies_bouldins': [float(x) for x in davies_bouldins],
        'optimal_k': int(best_k),
        'final_silhouette': float(final_sil),
        'final_davies_bouldin': float(final_db),
        'final_calinski_harabasz': float(final_ch),
        'dbscan_clusters': int(n_db_clusters),
        'dbscan_noise_points': int(n_db_noise),
        'dbscan_noise_pct': float(db_noise_pct),
        'iso_forest_anomalies': int(iso_anoms.sum()),
        'consensus_anomalies': int(overlap),
        'hierarchical_linkage_sample': linkage_matrix,
        'cluster_labels': {str(k): str(v) for k, v in cluster_labels.items()}
    }
    
    metrics_path = os.path.join(models_dir, "eval_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(eval_metrics, f, indent=4)
    print(f"Evaluation metrics JSON saved to: {metrics_path}")
    

if __name__ == "__main__":
    main()
