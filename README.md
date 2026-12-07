# Blinkit Sales Analysis

Data analysis project on Blinkit (grocery delivery) sales data. I cleaned the data in Python,
did some analysis on item types and outlets, and made a dashboard in Power BI.

## Files

- `blinkit_data.csv` - raw data (8523 rows)
- `Blinkit_Sales_Analysis.ipynb` - cleaning + analysis in Python
- `blinkit_cleaned_pbi.csv` - cleaned data exported from the notebook
- `Blinkit_Dashboard.pbix` - Power BI dashboard

## Tools

Python (Pandas, NumPy, Matplotlib, Seaborn, scikit-learn), Power BI, Jupyter Notebook

## Data cleaning

- Fixed `Item Fat Content` values (LF, low fat, reg -> Low Fat / Regular)
- Filled missing `Item Weight` with median weight of the same item type
- Replaced 0 `Item Visibility` with median of the item type
- Added `Outlet Age` column and some numeric columns for the model

## Dashboard

KPIs: Total Sales, Average Sales, Number of Items, Average Rating

Charts: sales by item type, fat content, outlet size, outlet location, outlet type and
establishment year, with slicers for outlet location, size and item type.

## Findings

- Total sales are about 1.2M from 8523 items, average rating is 3.97
- Fruits & Vegetables (14.8%) and Snack Foods (14.6%) sell the most
- 9 out of 16 item types make 80% of total sales
- Low Fat items make around 65% of sales
- Supermarket Type1 outlets give about 65% of the sales
- I also tried Linear Regression and Random Forest to predict sales. The R2 score was low
  (0.22 for Random Forest), so the given columns are not enough to predict sales well.

## How to run

```
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Blinkit_Sales_Analysis.ipynb
```

Open `Blinkit_Dashboard.pbix` in Power BI Desktop to see the dashboard.
