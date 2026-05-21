
import pandas as pd
import numpy as np
import os
import joblib
import sqlite3
from sklearn.cluster import DBSCAN

# Import preprocessing pipelines
from preprocess import clean_data, engineer_features, build_feature_matrix

def compute_risk_scores(df_scored: pd.DataFrame) -> pd.Series:
    """
    Computes a hybrid anti-money laundering (AML) Risk Score for each transaction:
    - DBSCAN noise outlier: +3
    - Isolation Forest anomaly: +2
    - Structuring flag (amount just below $10K CTR threshold): +1
    - High-risk country destination (NG, RU, KY, AE): +1
    - Prior suspicious activity reports (SAR) count: +prior_sar_count
    - High KYC risk score (>= 4.0): +1
    - High velocity / transaction spike vs. 30-day average (> 5.0): +1
    """
    dbscan_part = (df_scored['cluster_dbscan'] == -1).astype(int) * 3
    iso_part = (df_scored['iso_forest_anomaly'] == -1).astype(int) * 2
    
    structuring_part = df_scored['structuring_flag'].fillna(0).astype(int)
    high_risk_country_part = df_scored['is_high_risk_country'].fillna(0).astype(int)
    prior_sar_part = df_scored['prior_sar_count'].fillna(0).astype(int)
    
    kyc_part = (df_scored['kyc_risk_score'] >= 4.0).astype(int)
    
    # Velocity spike ratio calculation
    expected_7d = (df_scored['txn_count_30d'] / 4.0).clip(lower=0.1)
    velocity_ratio = df_scored['txn_count_7d'] / expected_7d
    velocity_part = (velocity_ratio > 3.0).astype(int) # Accelerating velocity
    
    # Amount vs. Average ratio
    avg_amt_clip = df_scored['avg_txn_amount_30d'].clip(lower=1.0)
    amt_vs_avg_ratio = df_scored['txn_amount'] / avg_amt_clip
    amt_vs_avg_part = (amt_vs_avg_ratio > 5.0).astype(int)
    
    risk_score = (
        dbscan_part +
        iso_part +
        structuring_part +
        high_risk_country_part +
        prior_sar_part +
        kyc_part +
        velocity_part +
        amt_vs_avg_part
    )
    return risk_score

def run_batch_scoring(raw_data_path: str = "data/raw/bank_transactions.csv", 
                        db_path: str = "outputs/flagged.db") -> pd.DataFrame:
    """
    Loads raw transaction data, preprocesses, scores using serialized models,
    computes risk scores, and writes results to a SQLite database.
    """
    
    script_dir = os.path.dirname(os.path.abspath(__file__))  
    project_root = os.path.dirname(script_dir)  
    
    # Use defaults relative to project root if not provided
    if raw_data_path is None:
        raw_data_path = os.path.join(project_root, "data/raw/bank_transactions.csv")
    if db_path is None:
        db_path = os.path.join(project_root, "outputs/flagged.db")
    
    models_dir = os.path.join(project_root, "models")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    
    # 1. Load Preprocessing Meta & Trained Models
    meta_path = os.path.join(models_dir, "preprocess_meta.joblib")
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    pca_path = os.path.join(models_dir, "pca.pkl")
    kmeans_path = os.path.join(models_dir, "kmeans.pkl")
    iso_path = os.path.join(models_dir, "isolation_forest.pkl")
    
    if not all(os.path.exists(p) for p in [meta_path, scaler_path, pca_path, kmeans_path, iso_path]):
        raise FileNotFoundError("Missing trained model files. Please run src/train_models.py first.")
        
    meta = joblib.load(meta_path)
    medians_dict = meta['medians_dict']
    categories_dict = meta['categories_dict']
    
    scaler = joblib.load(scaler_path)
    pca = joblib.load(pca_path)
    kmeans = joblib.load(kmeans_path)
    iso_forest = joblib.load(iso_path)
    
    # 2. Load Raw Batch Data
    print(f"Loading raw batch data from: {raw_data_path}")
    df_raw = pd.read_csv(raw_data_path)
    
    # 3. Apply Cleaning and Feature Engineering
    print("Preprocessing data batch...")
    df_clean, _ = clean_data(df_raw, is_training=False, medians_dict=medians_dict)
    df_engineered = engineer_features(df_clean)
    
    # 4. Generate Feature Matrix & Scale
    X, _ = build_feature_matrix(df_engineered, is_training=False, categories_dict=categories_dict)
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)
    
    # 5. ML Models Scoring
    print("Scoring transactions using K-Means and Isolation Forest...")
    # Predict KMeans Cluster
    df_clean['cluster_kmeans'] = kmeans.predict(X_pca)
    
    # Predict Isolation Forest Anomaly
    df_clean['iso_forest_anomaly'] = iso_forest.predict(X_scaled) # -1 = anomaly, 1 = normal
    df_clean['iso_forest_score'] = iso_forest.decision_function(X_scaled)
    
    # Fit DBSCAN on this batch to extract rolling outliers
    print("Running DBSCAN on batch data to surface structural density anomalies...")
    dbscan = DBSCAN(eps=2.5, min_samples=15, metric='euclidean')
    df_clean['cluster_dbscan'] = dbscan.fit_predict(X_scaled) # Outliers labeled as -1
    
    # 6. Calculate Combined Risk Score
    print("Calculating hybrid Risk Scores...")
    df_clean['risk_score'] = compute_risk_scores(df_clean)
    
    # 7. Write to SQLite Database
    print(f"Writing risk-scored transaction queue to SQLite database at: {db_path}...")
    conn = sqlite3.connect(db_path)
    
    # Make sure we store cleanly. Drop existing table to rebuild with fresh scores
    df_clean.to_sql("flagged_transactions", conn, if_exists="replace", index=False)
    
    # Create indexes for high-speed queries on the dashboard
    cursor = conn.cursor()
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_risk_score ON flagged_transactions (risk_score DESC);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_txn_id ON flagged_transactions (transaction_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_acct_type ON flagged_transactions (account_type);")
    conn.commit()
    conn.close()
    
    n_total = len(df_clean)
    n_high_risk = len(df_clean[df_clean['risk_score'] >= 4])
    n_anom = len(df_clean[(df_clean['cluster_dbscan'] == -1) | (df_clean['iso_forest_anomaly'] == -1)])
    
    print(f"Scored {n_total} transactions in batch.")
    print(f"  High Risk (Score >= 4): {n_high_risk} ({n_high_risk/n_total:.2%})")
    print(f"  Technically Flagged (outliers): {n_anom} ({n_anom/n_total:.2%})")
    print("Scoring job finished successfully.\n")
    
    return df_clean

if __name__ == "__main__":
    run_batch_scoring()
