# -*- coding: utf-8 -*-
"""
app.py

FastAPI backend application to serve the anti-money laundering (AML) / transaction surveillance
dashboard. Exposes endpoints for data querying, live sandbox predictions, metrics reporting,
and batch retrigger jobs, while serving static frontend assets.
"""

import os
import sys
import json
import sqlite3
import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Ensure src/ is in the system path for seamless module imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from preprocess import clean_data, engineer_features, build_feature_matrix
from score_batch import run_batch_scoring, compute_risk_scores

app = FastAPI(
    title="Bank Transaction Anomaly Detection Suite",
    description="An unsupervised ML surveillance system to flag suspicious banking operations.",
    version="1.0.0"
)

# Set up static directory structure
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(os.path.join(STATIC_DIR, "css"), exist_ok=True)
os.makedirs(os.path.join(STATIC_DIR, "js"), exist_ok=True)

# Define Prediction Input Schema (Pydantic)
class TransactionInput(BaseModel):
    account_type: str = Field(default="Checking", description="Type of bank account")
    account_age_months: int = Field(default=24, description="Age of the account in months")
    account_balance: float = Field(default=5000.0, description="Current balance of the account")
    customer_age: int = Field(default=35, description="Age of the customer in years")
    customer_segment: str = Field(default="Retail", description="Segment of the customer")
    txn_type: str = Field(default="Wire Transfer", description="Type of transaction")
    txn_direction: str = Field(default="Debit", description="Debit or Credit")
    txn_amount: float = Field(default=500.0, description="Amount of the transaction")
    counterparty_country: str = Field(default="US", description="Destination counterparty country ISO code")
    is_high_risk_country: int = Field(default=0, description="1 if country is high-risk, else 0")
    is_cross_border: int = Field(default=0, description="1 if transaction is cross-border, else 0")
    txn_count_7d: int = Field(default=3, description="Number of transactions in the last 7 days")
    txn_count_30d: int = Field(default=12, description="Number of transactions in the last 30 days")
    avg_txn_amount_30d: float = Field(default=400.0, description="Average spend over the last 30 days")
    max_txn_amount_30d: float = Field(default=1500.0, description="Maximum single spend over the last 30 days")
    unique_counterparties_30d: int = Field(default=4, description="Distinct counterparties in 30 days")
    cross_border_ratio_30d: float = Field(default=0.0, description="Ratio of cross border txns in 30 days")
    structuring_flag: int = Field(default=0, description="1 if amount is between $8,500 and $9,999, else 0")
    prior_sar_count: int = Field(default=0, description="Number of previously filed SARs")
    kyc_risk_score: float = Field(default=2.0, description="KYC risk score of the account (1.0 to 5.0)")
    hour_of_day: int = Field(default=12, description="Hour of transaction execution (0 to 23)")
    day_of_week: int = Field(default=2, description="Day of transaction execution (0=Mon, 6=Sun)")
    is_weekend: int = Field(default=0, description="1 if transaction occurs on weekend, else 0")
    month: int = Field(default=5, description="Month of transaction execution (1 to 12)")

# Root Endpoint: Serves front-end dashboard
@app.get("/", response_class=HTMLResponse)
def get_dashboard():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse(
            "<html><body><h1>Dashboard Front-End Assets Preparing...</h1><p>Please wait while assets are written.</p></body></html>",
            status_code=202
        )
    with open(index_path, 'r', encoding='utf-8') as f:
        return HTMLResponse(content=f.read(), status_code=200)

# API Endpoint: Retrieve model evaluations and metrics
@app.get("/api/models")
def get_model_metrics():
    metrics_path = "models/eval_metrics.json"
    if not os.path.exists(metrics_path):
        raise HTTPException(status_code=404, detail="Model evaluation metrics not found. Run model training first.")
    with open(metrics_path, 'r') as f:
        data = json.load(f)
        
    # Read cluster profiles CSV
    profiles_path = "models/cluster_profiles.csv"
    if os.path.exists(profiles_path):
        try:
            df_prof = pd.read_csv(profiles_path)
            data['cluster_profiles'] = df_prof.to_dict(orient='records')
        except Exception as e:
            data['cluster_profiles'] = []
    return data

# API Endpoint: Get Flagged Queue (paginated and filtered)
@app.get("/api/flagged")
def get_flagged_queue(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    min_risk: int = Query(0, ge=0),
    acct_type: str = Query(None),
    search: str = Query(None)
):
    db_path = "outputs/flagged.db"
    if not os.path.exists(db_path):
        # Retrigger scoring if SQLite DB is missing
        try:
            run_batch_scoring()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Database missing and batch scoring failed: {str(e)}")
            
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Construct dynamic query
    query = "SELECT * FROM flagged_transactions WHERE risk_score >= ?"
    params = [min_risk]
    
    if acct_type and acct_type.lower() != 'all':
        query += " AND LOWER(account_type) = LOWER(?)"
        params.append(acct_type)
        
    if search:
        query += " AND (transaction_id LIKE ? OR counterparty_country LIKE ? OR customer_segment LIKE ?)"
        search_term = f"%{search}%"
        params.extend([search_term, search_term, search_term])
        
    # Get total count before pagination
    count_query = f"SELECT COUNT(*) FROM ({query})"
    cursor.execute(count_query, params)
    total_records = cursor.fetchone()[0]
    
    # Sort and Paginate
    query += " ORDER BY risk_score DESC, transaction_id ASC LIMIT ? OFFSET ?"
    params.extend([limit, offset])
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    
    # Convert sqlite3.Row to dict
    records = [dict(row) for row in rows]
    conn.close()
    
    return {
        "total": total_records,
        "limit": limit,
        "offset": offset,
        "data": records
    }

# API Endpoint: Get Aggregate Analytics Stats
@app.get("/api/stats")
def get_analytics_stats():
    db_path = "outputs/flagged.db"
    if not os.path.exists(db_path):
        raise HTTPException(status_code=404, detail="Risk scoring database not found. Retrigger pipeline.")
        
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM flagged_transactions", conn)
    conn.close()
    
    if len(df) == 0:
        return {"total_transactions": 0}
        
    total_txns = len(df)
    high_risk_count = int((df['risk_score'] >= 4).sum())
    avg_risk_score = float(df['risk_score'].mean())
    max_risk_score = int(df['risk_score'].max())
    
    # Anomaly rate (DBSCAN noise or Isolation Forest anomaly flag)
    anomaly_count = int(((df['cluster_dbscan'] == -1) | (df['iso_forest_anomaly'] == -1)).sum())
    anomaly_rate = float(anomaly_count / total_txns)
    
    # Top suspicious countries
    country_risk = df.groupby('counterparty_country')['risk_score'].mean().round(2).to_dict()
    # High-risk flags sum by country
    country_risk_counts = df[df['risk_score'] >= 4].groupby('counterparty_country').size().to_dict()
    
    # Risk breakdown by transaction type
    type_risk = df.groupby('txn_type')['risk_score'].mean().round(2).to_dict()
    
    # K-Means cluster count distribution
    cluster_counts = df['cluster_kmeans'].value_counts().to_dict()
    # Convert numeric keys to string for JSON keys compatibility
    cluster_counts = {str(k): int(v) for k, v in cluster_counts.items()}
    
    return {
        "total_transactions": total_txns,
        "high_risk_count": high_risk_count,
        "high_risk_percentage": float(high_risk_count / total_txns),
        "average_risk_score": avg_risk_score,
        "maximum_risk_score": max_risk_score,
        "anomaly_count": anomaly_count,
        "anomaly_rate": anomaly_rate,
        "country_risk_means": country_risk,
        "country_high_risk_counts": country_risk_counts,
        "txn_type_risk_means": type_risk,
        "cluster_distribution": cluster_counts
    }

# API Endpoint: Predict Live Anomaly Score (Sandbox Mode)
@app.post("/api/predict")
def predict_single_transaction(txn: TransactionInput):
    models_dir = "models"
    meta_path = os.path.join(models_dir, "preprocess_meta.joblib")
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    pca_path = os.path.join(models_dir, "pca.pkl")
    kmeans_path = os.path.join(models_dir, "kmeans.pkl")
    iso_path = os.path.join(models_dir, "isolation_forest.pkl")
    
    if not all(os.path.exists(p) for p in [meta_path, scaler_path, pca_path, kmeans_path, iso_path]):
        raise HTTPException(status_code=503, detail="Models are not loaded on server. Run training first.")
        
    meta = joblib.load(meta_path)
    medians_dict = meta['medians_dict']
    categories_dict = meta['categories_dict']
    
    scaler = joblib.load(scaler_path)
    pca = joblib.load(pca_path)
    kmeans = joblib.load(kmeans_path)
    iso_forest = joblib.load(iso_path)
    
    # Convert single request to pandas dataframe
    input_dict = txn.model_dump()
    # Add temporary placeholder ID to comply with preprocessing drop statements
    input_dict['transaction_id'] = "TXNSIMULATOR"
    input_dict['timestamp'] = "2026-05-20 12:00:00"
    df_raw = pd.DataFrame([input_dict])
    
    try:
        # Preprocess using the custom pipeline (reusing medians and category definitions)
        df_clean, _ = clean_data(df_raw, is_training=False, medians_dict=medians_dict)
        df_engineered = engineer_features(df_clean)
        
        X, _ = build_feature_matrix(df_engineered, is_training=False, categories_dict=categories_dict)
        
        # Align column order with training features
        expected_cols = meta.get('feature_columns')
        if expected_cols:
            X = X.reindex(columns=expected_cols, fill_value=0.0)
            
        X_scaled = scaler.transform(X)
        X_pca = pca.transform(X_scaled)
        
        # 1. K-Means Assignment
        kmeans_cluster = int(kmeans.predict(X_pca)[0])
        
        # Get cluster profiles to retrieve label mapping
        profiles_path = "models/cluster_profiles.csv"
        cluster_label = f"Normal checking/retail cluster {kmeans_cluster}"
        if os.path.exists(profiles_path):
            df_prof = pd.read_csv(profiles_path)
            # Find cluster label in column
            # In our profile output, the index became cluster_kmeans
            if 'cluster_label' in df_prof.columns:
                # Find corresponding label
                idx_col = 'cluster_kmeans' if 'cluster_kmeans' in df_prof.columns else df_prof.columns[0]
                label_series = df_prof[df_prof[idx_col] == kmeans_cluster]['cluster_label']
                if not label_series.empty:
                    cluster_label = str(label_series.values[0])
                    
        # 2. Isolation Forest Scoring
        iso_anomaly = int(iso_forest.predict(X_scaled)[0]) # -1 = anomaly, 1 = normal
        iso_score = float(iso_forest.decision_function(X_scaled)[0])
        
        # 3. Simulate DBSCAN outlier status (Out of training data density)
        # Standard heuristic: If it falls far from K-Means cluster centroids or has high isolation score, label -1
        # To mimic DBSCAN outlier status, we calculate distance to its predicted K-Means centroid
        centroids = kmeans.cluster_centers_
        assigned_centroid = centroids[kmeans_cluster]
        distance_to_centroid = float(np.linalg.norm(X_pca[0] - assigned_centroid))
        
        # Standard threshold: If distance to centroid > 3.5, it represents a sparse out-of-density outlier (DBSCAN -1)
        simulated_dbscan_label = -1 if (distance_to_centroid > 3.5 or iso_anomaly == -1) else 0
        df_engineered['cluster_dbscan'] = simulated_dbscan_label
        
        # 4. Compute Isolation Anomaly Flag
        df_engineered['iso_forest_anomaly'] = iso_anomaly
        
        # 5. Combined AML Risk Score
        risk_score = int(compute_risk_scores(df_engineered)[0])
        
        # 6. Detail individual risk triggers for the compliance review breakdown
        triggers = []
        if simulated_dbscan_label == -1:
            triggers.append({"factor": "DBSCAN Density Outlier", "severity": "HIGH", "score": 3, "description": "Transaction falls outside normal density regions."})
        if iso_anomaly == -1:
            triggers.append({"factor": "Isolation Forest Anomaly Flag", "severity": "HIGH", "score": 2, "description": f"Isolates quickly under random cuts (raw score: {iso_score:.3f})."})
        if input_dict['structuring_flag'] == 1:
            triggers.append({"factor": "CTR Structuring Detection", "severity": "MEDIUM", "score": 1, "description": "Execution amount ($8.5K - $10K) is clustered directly below the reporting threshold."})
        if input_dict['is_high_risk_country'] == 1:
            triggers.append({"factor": "High-Risk Offshore Country Destination", "severity": "MEDIUM", "score": 1, "description": f"Counterparty country ({input_dict['counterparty_country']}) has systemic laundering risks."})
        if input_dict['prior_sar_count'] > 0:
            triggers.append({"factor": "Active Prior Suspicious Filings", "severity": "MEDIUM", "score": input_dict['prior_sar_count'], "description": f"{input_dict['prior_sar_count']} Suspicious Activity Reports filed on account."})
        if input_dict['kyc_risk_score'] >= 4.0:
            triggers.append({"factor": "High KYC Customer Risk Profile", "severity": "LOW", "score": 1, "description": "Customer maintains an elevated KYC risk rating."})
            
        expected_7d = max(0.1, input_dict['txn_count_30d'] / 4.0)
        vel_ratio = input_dict['txn_count_7d'] / expected_7d
        if vel_ratio > 3.0:
            triggers.append({"factor": "Velocity Accel Spike", "severity": "MEDIUM", "score": 1, "description": f"Transaction count in 7 days is {vel_ratio:.1f}x higher than the monthly baseline average."})
            
        ratio_30d = input_dict['txn_amount'] / max(1.0, input_dict['avg_txn_amount_30d'])
        if ratio_30d > 5.0:
            triggers.append({"factor": "Single Spend Vs Average Divergence", "severity": "HIGH", "score": 1, "description": f"Execution amount is {ratio_30d:.1f}x larger than typical monthly averages."})
            
        return {
            "status": "success",
            "kmeans_cluster": kmeans_cluster,
            "cluster_label": cluster_label,
            "isolation_forest_anomaly": iso_anomaly,
            "isolation_forest_score": iso_score,
            "dbscan_outlier_status": simulated_dbscan_label,
            "distance_to_centroid": distance_to_centroid,
            "risk_score": risk_score,
            "triggers": triggers
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline processing error: {str(e)}")

# API Endpoint: Retrigger Batch Scoring
@app.post("/api/retrigger")
def trigger_scoring_job(background_tasks: BackgroundTasks):
    raw_data_path = "data/raw/bank_transactions.csv"
    if not os.path.exists(raw_data_path):
        if os.path.exists("bank_transactions.csv"):
            raw_data_path = "bank_transactions.csv"
        else:
            raise HTTPException(status_code=404, detail="Source bank_transactions.csv file not found.")
            
    # Run in background to prevent request timing out
    background_tasks.add_task(run_batch_scoring, raw_data_path, "outputs/flagged.db")
    return {"status": "processing", "message": "Batch anomaly detection and risk scoring job has been queued."}

# Mount static files (MUST be mounted last so that it doesn't mask API routes)
app.mount("/static", StaticFiles(directory="static"), name="static")
