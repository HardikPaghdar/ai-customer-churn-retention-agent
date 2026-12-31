# Model card — synthetic customer churn

## Training and features
Seed 3102 generates 3,200 fictional accounts with recent/prior 30-day sessions, days inactive, support tickets, failed payments and tenure. Feature engineering produces relative usage decline, inactivity/30, tickets/5, failed payments/3 and short-tenure indicator 1/(1+tenure/6). Values are clipped. A simulated logistic label process generates 30-day outcome labels; regularized gradient descent fits logistic regression. First 80% training, final 20% holdout; standardization uses training data only. MRR and account IDs are not model features.

The API ranks accounts by model score. Scores ≥0.70 are High, scores ≥0.40 Moderate, otherwise Low. Signed model contributions = standardized feature × fitted coefficient; these explain relative log-odds, not causal churn reasons. The highest contribution selects a simple review suggestion; no outreach is sent. High-risk MRR sums exact integer cents for flagged accounts rather than predicting lost revenue.

## Evaluation and limitations
Synthetic holdout accuracy and Brier score describe only this generated dataset, not actual customer churn accuracy or financial outcomes. Real use needs time-split historical outcomes, leakage checks, calibration, monitoring, privacy review, customer consent and human control. No personal data should be submitted. Do not use the demo to make automated decisions about actual customers.
