# Bank Transaction Anomaly Detection

An end-to-end machine learning project for finding unusual bank transactions without a fraud label.

This project uses unsupervised learning to group similar transactions, surface outliers, rank suspicious cases, and serve the results through a FastAPI dashboard.

## What This Project Is

Most ML projects answer a question like:

- "Will this customer churn?"
- "Will this loan default?"
- "Is this email spam?"

Those projects have labels.

This one does not.

Here, the goal is closer to how a compliance analyst works in real life:

- look at transaction behavior
- find patterns that do not look normal
- rank the most suspicious cases for human review

### Simple analogy

Think of a classroom where no student has been marked as "good" or "bad."
Instead of grading them, you watch behavior:

- who suddenly starts showing up at strange hours
- who interacts with lots of new people at once
- who behaves very differently from their usual pattern

That is what this project does for bank transactions.

It does not say "this is definitely fraud."
It says "these transactions deserve attention first."

## Why This Project Matters

In anti-money laundering (AML) work, many suspicious behaviors are rare, messy, and not fully labeled.

That means a useful system must:

- clean dirty operational data
- engineer behavior-based features
- find natural groups in the data
- detect outliers from several angles
- give investigators a ranked review queue

This repository demonstrates that full workflow.

## What You Learn From This Project

If someone studies or builds this project, the main learnings are:

- how unsupervised learning differs from normal classification projects
- why feature scaling is critical for distance-based models
- how to turn raw transactions into behavior signals
- how clustering can help profile normal vs unusual activity
- how outlier detectors like DBSCAN and Isolation Forest complement each other
- how to convert model outputs into a practical risk score
- how to expose results through a lightweight production-style API

## Core Idea

The pipeline answers three questions:

1. What does normal transaction behavior look like?
2. Which transactions sit far away from normal patterns?
3. Which suspicious cases should a human investigate first?

## Project Workflow

The project flows like this:

1. Load raw bank transaction data
2. Clean duplicates, missing values, and dirty categorical labels
3. Engineer transaction-behavior features
4. One-hot encode categorical columns
5. Scale the features
6. Reduce dimensionality with PCA
7. Run clustering and anomaly detection models
8. Build a risk-ranked output table
9. Store results in SQLite
10. Serve the results with FastAPI

## Repository Structure

```text
Bank_transactions/
+-- app.py
+-- Dockerfile
+-- README.md
+-- requirements.txt
+-- scratch.md
+-- data/
|   +-- raw/
|       +-- bank_transactions.csv
+-- figures/
+-- models/
|   +-- cluster_profiles.csv
|   +-- eval_metrics.json
|   +-- isolation_forest.pkl
|   +-- kmeans.pkl
|   +-- pca.pkl
|   +-- preprocess_meta.joblib
|   +-- scaler.pkl
+-- notebooks/
|   +-- 01_eda.ipynb
|   +-- 02_feature_engineering.ipynb
|   +-- 03_clustering.ipynb
|   +-- 04_anomaly_report.ipynb
+-- outputs/
|   +-- flagged.db
+-- src/
|   +-- preprocess.py
|   +-- score_batch.py
|   +-- train_models.py
+-- static/
    +-- css/
    +-- index.html
    +-- js/
```

## Main Components

### `src/preprocess.py`

This is the data preparation layer. It:

- removes duplicates
- standardizes dirty category text
- creates missing-value flags
- imputes important fields
- engineers AML-style behavioral features
- creates the numeric model matrix

### `src/train_models.py`

This is the model-building script. It:

- loads the raw dataset
- preprocesses and engineers features
- scales the data
- applies PCA
- trains K-Means
- runs DBSCAN diagnostics
- trains Isolation Forest
- exports model artifacts and evaluation metrics

### `src/score_batch.py`

This is the batch scoring script. It:

- loads saved preprocessing settings and trained models
- scores a transaction batch
- computes a combined risk score
- writes the output into SQLite

### `app.py`

This is the serving layer. It exposes the scored results through FastAPI and powers the dashboard.

## Dataset Overview

The dataset is synthetic and designed for AML-style anomaly detection.

- around 8,000 transactions
- intentionally dirty categories
- missing values
- duplicates
- behavior patterns that should stand out during analysis

There is no fraud label column.

That means this project is not trying to predict a known answer.
It is trying to discover unusual behavior from structure in the data.

## What The Columns Mean

Below is the simple purpose of each important field.

| Column | Meaning | Why it matters |
|---|---|---|
| `transaction_id` | Unique transaction identifier | Used for traceability, not modeling |
| `timestamp` | When the transaction happened | Useful for time analysis |
| `hour_of_day` | Hour the transaction happened | Late-night activity can be suspicious |
| `day_of_week` | Day index from Monday to Sunday | Helps detect unusual timing |
| `is_weekend` | Weekend indicator | Weekend behavior can differ from normal business traffic |
| `month` | Month number | Helps identify seasonality |
| `account_type` | Type of bank account | Different account types behave differently |
| `account_age_months` | Account age in months | New accounts can be riskier or less stable |
| `account_balance` | Current balance | Gives context to transaction size |
| `customer_age` | Customer age | Adds behavioral context |
| `customer_segment` | Customer grouping such as Retail or SME | Segments have different transaction patterns |
| `txn_type` | Transaction channel or method | Wires, ACH, ATM, POS all behave differently |
| `txn_direction` | Debit or credit | Helps distinguish money in vs money out |
| `txn_amount` | Current transaction amount | One of the main anomaly signals |
| `counterparty_country` | Destination or source country | Geography is important in AML review |
| `is_high_risk_country` | Flag for riskier countries | Strong AML indicator |
| `is_cross_border` | Whether the transaction is international | Cross-border activity often needs extra review |
| `txn_count_7d` | Transaction count over the last 7 days | Detects recent spikes in activity |
| `txn_count_30d` | Transaction count over the last 30 days | Gives a longer behavioral baseline |
| `avg_txn_amount_30d` | Average amount over the last 30 days | Helps compare today vs normal |
| `max_txn_amount_30d` | Maximum transaction amount in the last 30 days | Flags unusual jumps |
| `unique_counterparties_30d` | Number of distinct counterparties | Many new parties can signal takeover or dispersal |
| `cross_border_ratio_30d` | Share of recent transactions that were cross-border | High ratios can be unusual |
| `structuring_flag` | Flag for amounts just below reporting thresholds | Common AML red flag |
| `prior_sar_count` | Prior suspicious activity report count | Historical risk context |
| `kyc_risk_score` | KYC risk level from 1 to 5 | Important built-in risk signal |

## Suspicious Patterns This Project Tries To Surface

The synthetic data includes behaviors that should look unusual to the models.

### Pattern A: Structuring and risky wire activity

What it looks like:

- wire transfers
- late-night timing
- high-risk countries
- amounts just under the reporting threshold

Why it matters:
This is a classic laundering-style pattern where someone tries to avoid attention by staying just below a trigger amount.

### Pattern B: Velocity spike or account takeover behavior

What it looks like:

- sudden jump in transaction count
- many new counterparties
- abnormal burst of activity

Why it matters:
This can resemble a compromised account being used to move funds quickly.

### Pattern C: Layering behavior

What it looks like:

- one transaction much larger than the account's normal average
- large cross-border movement
- mismatch between current amount and historical behavior

Why it matters:
This resembles funds being moved through multiple steps to obscure origin.

## Data Cleaning Decisions

This project includes realistic data problems and handles them on purpose.

### Duplicates

Duplicate transaction rows are removed during training, ignoring `transaction_id`.

### Missing values

Missing values are not treated as random noise only. In some cases, the fact that a value is missing is itself useful.

Examples:

- missing `counterparty_country` may reflect internal/system gaps
- missing `avg_txn_amount_30d` often happens for new accounts
- missing `kyc_risk_score` may indicate pending review

So the pipeline:

- creates missingness flags first
- then imputes values so the models can run

### Dirty category labels

The raw data includes inconsistent text such as:

- `wire transfer`
- `WIRE TRANSFER`
- `ACH `
- `sme`

These are standardized before modeling.

## Feature Engineering Explained Simply

Raw columns alone are not enough.

A transaction of `$9,000` is not automatically suspicious.
It becomes more meaningful when compared to normal behavior.

That is why this project creates behavior features such as:

- `amount_vs_avg_ratio`
  compares current amount to the account's normal recent average
- `amount_to_balance_ratio`
  compares transaction size to available balance
- `velocity_spike_ratio`
  shows whether recent activity is accelerating
- `counterparty_diversity`
  shows whether the account is suddenly interacting with many different parties
- `max_to_avg_ratio`
  shows whether one transaction is much larger than the normal recent pattern

### Another analogy

If a person usually spends `$20` a day and suddenly spends `$5,000`, that matters more than the `$5,000` alone.

The engineered features help the model think in that relative way.

## Why Scaling and PCA Matter

### Scaling

K-Means and similar algorithms use distance.

Without scaling, very large-number columns like `txn_amount` would dominate everything, while smaller-range columns like `kyc_risk_score` would barely matter.

Scaling makes the comparison fairer.

### PCA

After one-hot encoding and feature engineering, the dataset has many dimensions.

PCA compresses the signal into fewer components while keeping most of the useful variation.

That helps reduce noise and improves clustering stability.

## Models Used

### K-Means

Purpose:
Groups transactions into clusters of similar behavior.

Use in this project:

- build behavior groups
- profile what "normal" and "unusual" clusters look like

### DBSCAN

Purpose:
Find dense regions and mark sparse points as noise.

Use in this project:

- surface outliers directly
- catch transactions that do not fit well into normal density patterns

### Isolation Forest

Purpose:
Assign anomaly scores based on how easy a point is to isolate.

Use in this project:

- provide a second anomaly signal independent of clustering labels

## How Risk Scoring Works

The project does not rely on one model alone.

Instead, it combines several signals into one practical review score.

The score increases when a transaction:

- is labeled as DBSCAN noise
- is flagged by Isolation Forest
- has a structuring pattern
- involves a high-risk country
- has a high KYC risk score
- shows a strong velocity spike
- is much larger than its recent average
- belongs to an account with prior SAR history

This is useful because investigators usually need a ranked queue, not just raw model output.

## Explorations Included

The notebooks are there to show the thinking process, not just the final code.

### `notebooks/01_eda.ipynb`

Focus:

- data shape
- distributions
- anomaly-looking patterns
- correlation heatmaps

### `notebooks/02_feature_engineering.ipynb`

Focus:

- validating cleaned fields
- checking engineered ratios
- inspecting the final feature matrix

### `notebooks/03_clustering.ipynb`

Focus:

- K-Means sweeps
- silhouette and elbow views
- PCA-space cluster visualization
- DBSCAN outlier exploration

### `notebooks/04_anomaly_report.ipynb`

Focus:

- batch scoring
- reviewing highest-risk transactions
- summarizing the final anomaly queue

### `figures/`

This folder stores exported charts from the notebooks so the analysis leaves visible artifacts.

## How To Run The Project

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Train the models

This creates the preprocessing metadata, scaler, PCA model, K-Means model, Isolation Forest model, and evaluation files.

```bash
python src/train_models.py
```

## 3. Run batch scoring

This scores the dataset and writes ranked results into SQLite.

```bash
python src/score_batch.py
```

Output:

- `outputs/flagged.db`

## 4. Start the API and dashboard

Run the FastAPI app with Uvicorn:

```bash
uvicorn app:app --reload
```

Then open:

- [http://localhost:8000](http://localhost:8000)

## 5. Run the notebooks

If you want the exploratory workflow:

```bash
jupyter lab
```

Then open the notebooks in the `notebooks/` folder and run them in order.

## Production-Style Flow

The production-shaped idea is simple:

1. train models when the pipeline changes or you want to retrain
2. batch-score transactions on a schedule
3. serve the latest scored results through the API

In short:

```bash
python src/train_models.py
python src/score_batch.py
uvicorn app:app --host 0.0.0.0 --port 8000
```

### How to think about deployment

This is not a typical one-row-in, one-prediction-out fraud classifier.

It is better thought of as a review system:

- retrain occasionally
- score in batches
- present a ranked queue to analysts

That is why the batch script and the API both matter.

## API Purpose

The FastAPI layer exists so the project is not just notebook work.

It makes the results usable.

Typical responsibilities include:

- serving ranked flagged transactions
- exposing summary statistics
- exposing model metrics and cluster profiles
- supporting a UI/dashboard

## Files Produced By The Pipeline

After training and scoring, the important artifacts are:

- `models/scaler.pkl`
- `models/pca.pkl`
- `models/kmeans.pkl`
- `models/isolation_forest.pkl`
- `models/preprocess_meta.joblib`
- `models/eval_metrics.json`
- `models/cluster_profiles.csv`
- `outputs/flagged.db`

## What "Done" Looks Like

A successful run of this project means:

- the data has been cleaned consistently
- the engineered features make business sense
- the models surface unusual behavioral groups
- suspicious cases are ranked into a review queue
- the API can serve the results
- the notebooks explain how the conclusions were reached

## Good Talking Points For Interviews or Portfolio Review

If you present this project, the strongest points are:

- it solves a realistic unlabeled anomaly-detection problem
- it handles dirty data instead of assuming perfect inputs
- it uses both clustering and anomaly detection, not just one technique
- it translates technical model output into an investigator-friendly risk queue
- it includes both exploration notebooks and a serving layer

## Tech Stack

- Python
- Pandas
- NumPy
- scikit-learn
- SciPy
- Matplotlib
- Seaborn
- FastAPI
- Uvicorn
- SQLite
- JupyterLab

## Notes

- The dataset is synthetic.
- This project is for learning, experimentation, and portfolio demonstration.
- The risk score is a prioritization tool, not a final legal decision.

