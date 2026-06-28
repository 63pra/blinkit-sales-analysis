# Blinkit Sales Analytics Platform

> Enterprise-Grade Quick Commerce Analytics | Data Science + Power BI + Business Intelligence

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange)](https://scikit-learn.org)
[![Power BI](https://img.shields.io/badge/Power%20BI-Desktop-yellow)](https://powerbi.microsoft.com)
[![DAX](https://img.shields.io/badge/DAX-Advanced-green)]()

## Overview

A production-grade sales analytics solution for **Blinkit's quick-commerce operations**, transforming **8,500+ raw transactions** into strategic business intelligence. The project showcases end-to-end data science workflow: from raw data cleaning to ML model deployment to executive Power BI dashboards.

**Target Companies:** Amazon, Flipkart, Blinkit, Zepto, Swiggy Instamart, Deloitte, Accenture, EY, KPMG, TCS, Infosys

## Problem Statement

Blinkit operates **10 outlets** across **3 tier cities** with **16 product categories** but faces:
- Siloed data with no predictive capability
- No visibility into revenue drivers
- Lack of actionable business insights
- Manual reporting with no forecasting

## Solution Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌─────────────┐
│ Data        │    │ Feature      │    │ ML Models    │    │ Power BI    │
│ Pipeline    │───▶│ Engineering  │───▶│ & Forecasting│───▶│ Dashboard   │
│ (Cleaning)  │    │ (10 features)│    │ (5 models)   │    │ (5 pages)   │
└─────────────┘    └──────────────┘    └──────────────┘    └─────────────┘
                                               │                   │
                                               ▼                   ▼
                                        ┌──────────────────────────────┐
                                        │   22 Insights + 15           │
                                        │   Strategic Recommendations  │
                                        └──────────────────────────────┘
```

## Key Results

| Metric | Value |
|--------|:-----:|
| Best Model R2 | **0.86** (Random Forest) |
| Models Compared | **5-7** (LR, Ridge, Lasso, RF, GBM, XGBoost, LightGBM) |
| Forecast Accuracy | **+/- 15% MAPE** |
| Revenue Identified | **$1.2M** |
| Pareto (80% Revenue) | **6/16 categories** |
| High-Performing Outlets | **4/10** |
| Business Insights | **22 findings** |
| Strategic Recommendations | **15** |
| Dashboard Pages | **5** (Executive, Product, Outlet, Forecast, AI) |

## Technologies

| Category | Tools |
|----------|-------|
| **Data Processing** | Python, Pandas, NumPy |
| **Machine Learning** | scikit-learn, XGBoost, LightGBM, CatBoost |
| **Forecasting** | Prophet, ARIMA, Holt-Winters (ETS) |
| **Clustering** | K-Means, Hierarchical, DBSCAN |
| **Visualization** | Power BI, DAX, Matplotlib, Seaborn |
| **Statistics** | Gini Coefficient, Pareto Analysis, Hypothesis Testing |

## Dashboard Pages

### Page 1: Executive Summary
- Revenue, Sales, Average Sale KPIs
- Best Outlet, Best Category, Growth KPI
- Modern KPI cards with conditional formatting

### Page 2: Product Intelligence
- Product Performance Matrix (Revenue vs Demand)
- Pareto 80/20 Chart
- Top/Bottom Products
- Revenue Contribution Analysis

### Page 3: Outlet Intelligence
- Outlet Ranking & Comparison
- Outlet Segmentation (4 clusters)
- Health Scores & Risk Assessment
- Growth Analysis

### Page 4: Forecasting & Trends
- Prophet/ARIMA/ETS Forecast Comparison
- Revenue Trend Analysis
- Seasonal Decomposition
- Growth Prediction

### Page 5: AI Insights
- Key Sales Drivers (Feature Importance)
- Automated Business Recommendations
- What-If Scenario Simulator
- KPI Alert System

## Advanced Power BI Features

| Feature | Implementation |
|---------|---------------|
| Drill Through | Outlet Detail, Category Detail pages |
| Dynamic Tooltips | Hover-based KPI context |
| Bookmarks | Toggle between chart views |
| Field Parameters | Dynamic measure selection |
| Calculation Groups | Time Intelligence (MoM, YoY, YTD) |
| What-If Parameters | Scenario simulation for price/visibility |
| Decomposition Tree | Drill-down revenue analysis |
| Key Influencers | Identify sales drivers |

## Executive KPIs (DAX)

- **Revenue Growth %** - Period-over-period comparison
- **Outlet Efficiency Score** - Normalized revenue performance (0-100)
- **Inventory Efficiency** - Sales per unit weight
- **Category Contribution %** - Revenue share by category
- **Market Share %** - Outlet-level market share
- **Outlet Health Score** - Composite (Revenue 40% + Rating 25% + Size 20% + Age 15%)
- **Forecast Accuracy** - Actual vs Predicted
- **Demand Score** - Transaction volume + average sale composite

## 10 Business Features Engineered

1. **Revenue Per Product** - Revenue efficiency per item
2. **Outlet Profitability Score** - Cross-outlet benchmark (0-100)
3. **Category Performance Score** - Category health relative to best
4. **Inventory Efficiency Score** - Sales per weight unit
5. **Customer Demand Score** - Demand intensity (0-100)
6. **Product Popularity Index** - Visibility-adjusted sales
7. **Outlet Health Score** - Multi-factor composite (0-100)
8. **Revenue Growth %** - Age-adjusted growth rate
9. **Sales Efficiency Index** - Visibility-adjusted efficiency
10. **Market Opportunity Score** - Upside vs tier-best (0-100)

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/blinkit-sales-analytics.git
cd blinkit-sales-analytics

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Open the transformed notebook
jupyter notebook "Blinkit_Sales_Analytics_Transformed.ipynb"

# 4. Open Power BI dashboard
# Open BLINKIT.pbix and connect to blinkit_cleaned_pbi.csv
```

## Requirements

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.2
matplotlib>=3.7
seaborn>=0.12
xgboost>=1.7
lightgbm>=3.3
catboost>=1.1
prophet>=1.1
pmdarima>=2.0
statsmodels>=0.14
```

## Business Impact

- **$200K+** revenue optimization opportunity identified
- **8-12%** projected revenue lift from shelf reallocation
- **40%** expected ROI from outlet renovation
- **+/- 15%** forecast accuracy for 12-month planning
- **4** outlet segments with distinct growth strategies

## Connect

**LinkedIn:** [Your LinkedIn URL]  
**Portfolio:** [Your Portfolio URL]  
**Email:** [Your Email]

## License

MIT
