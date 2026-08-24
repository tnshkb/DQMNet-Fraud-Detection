\# DQMNet: Dynamic Quality-aware MLOps Network for Credit Card Fraud Detection



!\[Python](https://img.shields.io/badge/Python-3.10-blue)

!\[FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-green)

!\[Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

!\[License](https://img.shields.io/badge/License-MIT-yellow)



\## Overview



DQMNet is an end-to-end adaptive fraud detection framework that addresses three core production challenges simultaneously:



\- \*\*C1 - Input Unreliability:\*\* Per-transaction data quality estimation

\- \*\*C2 - Static Ensemble Weights:\*\* Quality-aware stacking ensemble

\- \*\*C3 - Temporal Distribution Shift:\*\* Continual MLOps governance



\## Three Core Modules



\### 1. TQE - Transactional Quality Estimation

\- Computes per-transaction quality vector \[missing, outlier, range, consistency]

\- Trains Random Forest quality estimator on controlled corruption experiments

\- Outputs reliability score Q\_i in \[0,1]

\- Gamma-optimized Brier Score calibration



\### 2. QASE - Quality-Aware Stacking Ensemble

\- Combines Random Forest + Isolation Forest + Quality Score

\- Gradient Boosting meta-learner

\- F2-optimized threshold selection



\### 3. TDIC - Temporal Drift Intelligence and Continual MLOps

\- Importance-weighted PSI + KL + KS drift monitoring

\- System Health Index

\- Champion-Challenger deployment protocol



\## Results



\### ULB Credit Card Dataset

| Metric | Mean | Std |

|--------|------|-----|

| Precision | 0.8844 | 0.0574 |

| Recall | 0.6865 | 0.0752 |

| F1 Score | 0.7692 | 0.0457 |

| AUPRC | 0.7752 | 0.0402 |



\### PaySim Mobile Money Dataset

| Metric | Mean | Std |

|--------|------|-----|

| Precision | 0.8056 | 0.1210 |

| Recall | 0.5750 | 0.0935 |

| F1 Score | 0.6580 | 0.0582 |

| AUPRC | 0.6928 | 0.0740 |



\## Project Structure

DQMNet/

├── validation/ TQE Module

├── pipeline/ QASE Module

├── drift/ TDIC Module

├── dashboard/ Streamlit Dashboard

├── utils/ SHAP Explainability

├── models/ Trained Models

├── Experiments/ Results and Plots

├── data/ Datasets

├── api.py FastAPI REST API

└── train\_quality.py Training Script





\## Installation

git clone https://github.com/YOUR\_USERNAME/DQMNet.git

cd DQMNet

pip install -r requirements.txt





\## Usage



\### Run Dashboard



streamlit run dashboard/app.py





\### Run REST API



python -m uvicorn api:app --reload



Open: http://localhost:8000/docs



\### Train Quality Model



python train\_quality.py





\## API Endpoints



| Method | Endpoint | Description |

|--------|----------|-------------|

| GET | /health | Health check |

| POST | /predict | Single prediction with SHAP |

| POST | /predict/batch | Batch prediction |

| GET | /model/info | Model information |



\## Datasets



\- ULB Credit Card Fraud Detection - 284,807 transactions

\- PaySim Synthetic Mobile Money - 6,362,620 transactions



\## Research Paper



DQMNet: A Dynamic Quality-Aware Adaptive MLOps Framework for Drift-Resilient Credit Card Fraud Detection



Authors: Tanishka Bora, Saswati Baruah, Shifa Ahmad

Institution: Assam Don Bosco University



\## Technologies



\- Python 3.10

\- scikit-learn, NumPy, Pandas, SciPy

\- Streamlit, FastAPI, SHAP

\- imbalanced-learn (SMOTE)



\## License



MIT License - see LICENSE file for details.

