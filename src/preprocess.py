# -*- coding: utf-8 -*-
"""
preprocess.py

This module contains data cleaning, feature engineering, and preprocessing functions
for the Bank Transaction Anomaly Detection pipeline. It supports both bulk processing
of dataframes (during training and batch scoring) and single-row processing (for the FastAPI sandbox).
"""

import pandas as pd
import numpy as np
import os
import joblib

# Core countries to keep explicit. Rare countries map to "Other".
CORE_COUNTRIES = ["US", "UK", "CA", "DE", "SG", "NG", "RU", "KY", "AE"]

def clean_data(df: pd.DataFrame, is_training: bool = True, medians_dict: dict = None) -> tuple[pd.DataFrame, dict]:
    """
    Cleans raw, dirty transaction data:
    1. Removes duplicate rows (for training data only).
    2. Corrects categorical inconsistencies (whitespace, casing, typos).
    3. Handles missing values with flags and imputation.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw transaction dataframe.
    is_training : bool
        If True, drops duplicates and computes medians. If False, uses provided medians_dict.
    medians_dict : dict
        Precomputed medians for avg_txn_amount_30d grouped by account_type.
        
    Returns:
    --------
    df_cleaned : pd.DataFrame
        Cleaned and imputed dataframe.
    medians : dict
        Calculated or loaded medians used for imputation.
    """
    # Create a copy to prevent SettingWithCopyWarning
    df = df.copy()
    
    # 1. Handle Duplicates (only drop during training)
    if is_training:
        # Drop duplicates on all columns EXCEPT transaction_id
        cols_to_check = [col for col in df.columns if col != 'transaction_id']
        df = df.drop_duplicates(subset=cols_to_check)
        
    # 2. Categorical Inconsistency Cleaning
    # Clean txn_type
    if 'txn_type' in df.columns:
        df['txn_type'] = df['txn_type'].astype(str).str.strip().str.title()
        # Manual cleanups
        type_mapping = {
            "Ach": "ACH",
            "Atm Withdrawal": "ATM Withdrawal",
            "Pos Purchase": "POS Purchase",
            "Nan": "POS Purchase" # Default fallback for missing
        }
        df['txn_type'] = df['txn_type'].replace(type_mapping)
        
    # Clean account_type
    if 'account_type' in df.columns:
        df['account_type'] = df['account_type'].astype(str).str.strip().str.title()
        # Fallback for missing/nan
        df['account_type'] = df['account_type'].replace({"Nan": "Checking"})
        
    # Clean customer_segment
    if 'customer_segment' in df.columns:
        df['customer_segment'] = df['customer_segment'].astype(str).str.strip().str.title()
        df['customer_segment'] = df['customer_segment'].replace({"Sme": "SME", "Nan": "Retail"})

    # Clean txn_direction
    if 'txn_direction' in df.columns:
        df['txn_direction'] = df['txn_direction'].astype(str).str.strip().str.title()
        df['txn_direction'] = df['txn_direction'].replace({"Nan": "Debit"})

    # 3. Create Missingness Flags BEFORE Imputation
    df['counterparty_missing'] = df['counterparty_country'].isnull().astype(int)
    df['kyc_pending'] = df['kyc_risk_score'].isnull().astype(int)
    df['is_new_account'] = (df['account_age_months'] <= 1).astype(int)
    
    # 4. Impute counterparty_country (MNAR / System gap -> US domestic default)
    df['counterparty_country'] = df['counterparty_country'].fillna("US").astype(str).str.strip().str.upper()
    
    # 5. Impute kyc_risk_score (MNAR -> Fill with midpoint 3.0)
    df['kyc_risk_score'] = df['kyc_risk_score'].fillna(3.0).astype(float)
    
    # 6. Impute avg_txn_amount_30d (Missing for new accounts -> group median by account_type)
    computed_medians = {}
    if is_training:
        # Calculate medians on non-nulls grouped by account_type
        medians_series = df.groupby('account_type')['avg_txn_amount_30d'].median()
        global_median = df['avg_txn_amount_30d'].median()
        if pd.isna(global_median):
            global_median = 200.0 # Standard fallback
            
        for acct_type in ['Checking', 'Savings', 'Business', 'Student', 'Premium']:
            val = medians_series.get(acct_type, global_median)
            if pd.isna(val):
                val = global_median
            computed_medians[acct_type] = float(val)
        computed_medians['global'] = float(global_median)
        medians_dict = computed_medians
    else:
        if not medians_dict:
            # Fallbacks if none provided
            medians_dict = {
                'Checking': 200.0,
                'Savings': 150.0,
                'Business': 1200.0,
                'Student': 50.0,
                'Premium': 600.0,
                'global': 200.0
            }
            
    # Apply Group Imputation
    # Find rows with missing avg_txn_amount_30d
    missing_avg_mask = df['avg_txn_amount_30d'].isnull()
    if missing_avg_mask.any():
        def get_imputed_val(row):
            acct = row['account_type']
            return medians_dict.get(acct, medians_dict['global'])
        
        df.loc[missing_avg_mask, 'avg_txn_amount_30d'] = df[missing_avg_mask].apply(get_imputed_val, axis=1)
        
    return df, medians_dict

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers ratio features, time-based flags, and log transforms for clustering.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned transaction dataframe.
        
    Returns:
    --------
    df_engineered : pd.DataFrame
        Engineered dataframe.
    """
    df = df.copy()
    
    # 1. Advanced AML Ratios (Using clip to avoid division by zero or NaN issues)
    df['amount_vs_avg_ratio'] = df['txn_amount'] / df['avg_txn_amount_30d'].clip(lower=1.0)
    df['amount_to_balance_ratio'] = df['txn_amount'] / df['account_balance'].clip(lower=1.0)
    
    # velocity_spike_ratio = count_7d / expected_weekly_count (count_30d / 4)
    expected_7d_count = (df['txn_count_30d'] / 4.0).clip(lower=0.1)
    df['velocity_spike_ratio'] = df['txn_count_7d'] / expected_7d_count
    
    # counterparty_diversity = unique / total_30d
    df['counterparty_diversity'] = df['unique_counterparties_30d'] / df['txn_count_30d'].clip(lower=1.0)
    
    # max_to_avg_ratio = max / avg
    df['max_to_avg_ratio'] = df['max_txn_amount_30d'] / df['avg_txn_amount_30d'].clip(lower=1.0)
    
    # 2. Log Transformations to stabilize heavily skewed financial features
    df['log_txn_amount'] = np.log1p(df['txn_amount'])
    df['log_account_balance'] = np.log1p(df['account_balance'])
    df['log_avg_30d_spend'] = np.log1p(df['avg_txn_amount_30d'])
    df['log_max_30d_spend'] = np.log1p(df['max_txn_amount_30d'])
    
    # 3. Time-Based Flags
    df['is_late_night'] = df['hour_of_day'].between(1, 4).astype(int)
    df['is_business_hours'] = df['hour_of_day'].between(9, 17).astype(int)
    
    # 4. Map rare countries to "Other"
    df['counterparty_country'] = df['counterparty_country'].apply(lambda c: c if c in CORE_COUNTRIES else "Other")
    
    return df

def build_feature_matrix(df_engineered: pd.DataFrame, is_training: bool = True, categories_dict: dict = None) -> tuple[pd.DataFrame, dict]:
    """
    Extracts numerical features and performs One-Hot Encoding on categorical columns.
    Ensures that encoding columns match exactly between training and inference phases.
    
    Parameters:
    -----------
    df_engineered : pd.DataFrame
        Engineered transaction dataframe.
    is_training : bool
        If True, fits one-hot columns and returns category lists. If False, aligns to categories_dict.
    categories_dict : dict
        Dict mapping column name to list of expected OHE values.
        
    Returns:
    --------
    X : pd.DataFrame
        Numeric feature matrix ready for scaling.
    categories_dict : dict
        Mapping of categorical features to OHE columns.
    """
    # Columns to drop directly (non-features)
    drop_cols = ['transaction_id', 'timestamp']
    df_features = df_engineered.drop(columns=[col for col in drop_cols if col in df_engineered.columns])
    
    categorical_cols = ['account_type', 'customer_segment', 'txn_type', 'txn_direction', 'counterparty_country']
    
    # Ensure all categoricals are object/string type
    for col in categorical_cols:
        if col in df_features.columns:
            df_features[col] = df_features[col].astype(str)
            
    if is_training:
        categories_dict = {}
        for col in categorical_cols:
            if col in df_features.columns:
                # Find all unique categories
                categories_dict[col] = sorted(list(df_features[col].unique()))
                
    # Perform manual One-Hot Encoding to ensure stable alignment
    ohe_dfs = []
    non_cat_cols = [col for col in df_features.columns if col not in categorical_cols]
    ohe_dfs.append(df_features[non_cat_cols])
    
    for col in categorical_cols:
        if col in categories_dict:
            # Create a column for each expected category
            for cat in categories_dict[col]:
                col_name = f"{col}_{cat}"
                if col in df_features.columns:
                    ohe_dfs.append(pd.DataFrame({col_name: (df_features[col] == cat).astype(float)}, index=df_features.index))
                else:
                    # Column missing from input, fill with zeros
                    ohe_dfs.append(pd.DataFrame({col_name: np.zeros(len(df_features))}, index=df_features.index))
                    
    X = pd.concat(ohe_dfs, axis=1)
    
    # Make sure we don't have infinite values or NaNs in numericals
    # Fill any remaining NaNs with 0 (should not happen after clean_data)
    X = X.fillna(0.0)
    
    # Replace infinite values with large numbers
    X = X.replace([np.inf, -np.inf], 0.0)
    
    return X, categories_dict
