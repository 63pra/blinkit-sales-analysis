import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Blinkit Sales Analytics", layout="wide")
sns.set_style('whitegrid')
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B']

@st.cache_data
def load_and_clean():
    df = pd.read_csv("blinkit_data.csv", encoding='utf-8-sig')
    df['Item Fat Content'] = df['Item Fat Content'].str.strip().str.lower()
    fat_map = {'lf': 'Low Fat', 'low fat': 'Low Fat', 'reg': 'Regular', 'regular': 'Regular'}
    df['Item Fat Content'] = df['Item Fat Content'].replace(fat_map).str.title()
    df['Outlet Age'] = 2026 - df['Outlet Establishment Year']
    vm = df.loc[df['Item Visibility'] > 0, 'Item Visibility'].median()
    df['Item Visibility'] = df['Item Visibility'].replace(0, np.nan)
    df['Item Visibility'] = df.groupby('Item Type')['Item Visibility'].transform(lambda x: x.fillna(x.median()) if x.notna().any() else x.fillna(vm))
    df['Item Visibility'] = df['Item Visibility'].fillna(vm)
    df['Item Weight'] = df.groupby('Item Type', group_keys=False)['Item Weight'].apply(lambda x: x.fillna(x.median()))
    df['Item Weight'] = df['Item Weight'].fillna(df['Item Weight'].median())
    df.columns = [c.strip().replace(' ', '_') for c in df.columns]
    df['Outlet_Type_Rank'] = df['Outlet_Type'].map({'Supermarket Type3': 3, 'Supermarket Type2': 2, 'Supermarket Type1': 1, 'Grocery Store': 0})
    df['Tier_Num'] = df['Outlet_Location_Type'].map({'Tier 1': 1, 'Tier 2': 2, 'Tier 3': 3})
    df['Size_Num'] = df['Outlet_Size'].map({'Small': 1, 'Medium': 2, 'High': 3})
    df['Fat_Num'] = (df['Item_Fat_Content'] == 'Regular').astype(int)
    return df

df = load_and_clean()

st.sidebar.title("Blinkit Analytics")
page = st.sidebar.radio("Navigate", ["Executive Summary", "Demand Analysis", "Pareto Analysis", "Outlet Analysis", "ML Models", "Clustering", "Forecasting", "What-If"])

outlets = st.sidebar.multiselect("Outlets", df['Outlet_Identifier'].unique(), default=df['Outlet_Identifier'].unique()[:3])
tiers = st.sidebar.multiselect("Tiers", df['Outlet_Location_Type'].unique(), default=df['Outlet_Location_Type'].unique())
cats = st.sidebar.multiselect("Categories", df['Item_Type'].unique(), default=[])

filtered = df[df['Outlet_Identifier'].isin(outlets) & df['Outlet_Location_Type'].isin(tiers)]
if cats:
    filtered = filtered[filtered['Item_Type'].isin(cats)]

total_rev = filtered['Sales'].sum()
avg_rating = filtered['Rating'].mean()
txn_count = len(filtered)

if page == "Executive Summary":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"${total_rev:,.0f}")
    c2.metric("Avg Rating", f"{avg_rating:.2f}")
    c3.metric("Transactions", f"{txn_count:,}")
    c4.metric("Outlets", filtered['Outlet_Identifier'].nunique())

    st.subheader("Revenue by Category")
    fig, ax = plt.subplots(figsize=(10, 4))
    cat_rev = filtered.groupby('Item_Type')['Sales'].sum().sort_values()
    cat_rev.plot(kind='barh', ax=ax, color=colors[0])
    ax.set_xlabel('Revenue ($)')
    st.pyplot(fig)

    st.subheader("Revenue by Outlet")
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    out_rev = filtered.groupby('Outlet_Identifier')['Sales'].sum().sort_values()
    out_rev.plot(kind='barh', ax=ax2, color=colors[1])
    ax2.set_xlabel('Revenue ($)')
    st.pyplot(fig2)

elif page == "Demand Analysis":
    st.subheader("Category Demand")
    cat_demand = filtered.groupby('Item_Type').agg({'Sales': ['sum', 'mean', 'count']}).round(2)
    cat_demand.columns = ['Total_Revenue', 'Avg_Revenue', 'Transaction_Count']
    cat_demand = cat_demand.sort_values('Total_Revenue', ascending=False)
    cat_demand['Share_%'] = (cat_demand['Total_Revenue'] / cat_demand['Total_Revenue'].sum() * 100).round(1)
    st.dataframe(cat_demand, use_container_width=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    top10 = cat_demand.head(10)
    axes[0].barh(range(len(top10)), top10['Total_Revenue'], color=colors)
    axes[0].set_yticks(range(len(top10)))
    axes[0].set_yticklabels(top10.index)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Revenue ($)')
    axes[1].pie(cat_demand['Share_%'], labels=cat_demand.index, autopct='%1.1f%%', startangle=90)
    st.pyplot(fig)

elif page == "Pareto Analysis":
    st.subheader("80/20 Rule")
    item_rev = filtered.groupby('Item_Type')['Sales'].sum().sort_values(ascending=False).reset_index()
    item_rev['Cum_%'] = item_rev['Sales'].cumsum() / item_rev['Sales'].sum() * 100
    pareto_idx = (item_rev['Cum_%'] >= 80).idxmax()
    st.info(f"Top {pareto_idx + 1}/{len(item_rev)} categories drive {item_rev['Cum_%'].iloc[pareto_idx]:.1f}% of revenue")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(range(len(item_rev)), item_rev['Sales'], color=colors[0], alpha=0.7)
    ax2 = ax.twinx()
    ax2.plot(range(len(item_rev)), item_rev['Cum_%'], 'o-', color=colors[2], lw=2)
    ax2.axhline(y=80, color='red', ls='--', alpha=0.5)
    ax.set_xticks(range(len(item_rev)))
    ax.set_xticklabels(item_rev['Item_Type'], rotation=45, ha='right')
    st.pyplot(fig)

elif page == "Outlet Analysis":
    st.subheader("Outlet Performance")
    outlet_stats = filtered.groupby('Outlet_Identifier').agg({'Sales': ['sum', 'mean', 'count'], 'Rating': 'mean'}).round(2)
    outlet_stats.columns = ['Total_Revenue', 'Avg_Transaction', 'Transaction_Count', 'Avg_Rating']
    outlet_stats = outlet_stats.sort_values('Total_Revenue', ascending=False)
    outlet_stats['Share_%'] = (outlet_stats['Total_Revenue'] / outlet_stats['Total_Revenue'].sum() * 100).round(1)
    st.dataframe(outlet_stats, use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    outlet_stats['Total_Revenue'].plot(kind='bar', ax=ax, color=colors)
    ax.set_ylabel('Revenue ($)')
    st.pyplot(fig)

    st.subheader("Revenue by Tier & Type")
    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(filtered.groupby('Outlet_Location_Type').agg({'Sales': ['sum', 'mean', 'count']}).round(2))
    with c2:
        st.dataframe(filtered.groupby('Outlet_Type').agg({'Sales': ['sum', 'mean', 'count']}).round(2))

elif page == "ML Models":
    st.subheader("Sales Prediction Models")
    ml_df = df[['Item_Fat_Content', 'Item_Type', 'Outlet_Establishment_Year', 'Outlet_Location_Type',
                'Outlet_Size', 'Outlet_Type', 'Item_Visibility', 'Item_Weight', 'Rating', 'Sales',
                'Outlet_Age', 'Tier_Num', 'Size_Num', 'Outlet_Type_Rank']].copy()
    cat_cols = ['Item_Fat_Content', 'Item_Type', 'Outlet_Location_Type', 'Outlet_Size', 'Outlet_Type']
    num_cols = ['Item_Visibility', 'Item_Weight', 'Rating', 'Outlet_Age', 'Tier_Num', 'Size_Num', 'Outlet_Type_Rank']
    prep = ColumnTransformer([('num', StandardScaler(), num_cols), ('cat', OneHotEncoder(drop='first', sparse_output=False), cat_cols)])
    X = ml_df.drop('Sales', axis=1)
    y = ml_df['Sales']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        'Linear': LinearRegression(), 'Ridge': Ridge(alpha=1.0), 'Lasso': Lasso(alpha=0.01),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
        'GBM': GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    }
    results = []
    for name, model in models.items():
        pipe = Pipeline([('prep', prep), ('model', model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        cv = cross_val_score(pipe, X_train, y_train, cv=3, scoring='r2')
        results.append({'Model': name, 'R2': round(r2, 4), 'RMSE': round(rmse, 3), 'CV': round(cv.mean(), 4)})

    res_df = pd.DataFrame(results).sort_values('R2', ascending=False)
    st.dataframe(res_df, use_container_width=True)
    st.caption(f"Best: {res_df.iloc[0]['Model']} (R2 = {res_df.iloc[0]['R2']})")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(range(len(res_df)), res_df['R2'], color=[colors[0] if r >= 0.8 else colors[3] for r in res_df['R2']])
    ax.set_yticks(range(len(res_df)))
    ax.set_yticklabels(res_df['Model'])
    ax.set_xlabel('R2 Score')
    ax.set_xlim(0, 1)
    ax.axvline(x=0.8, color='green', ls='--', alpha=0.5)
    st.pyplot(fig)

elif page == "Clustering":
    st.subheader("Outlet Segmentation")
    of = df.groupby('Outlet_Identifier').agg({'Sales': ['sum', 'mean', 'count', 'std'], 'Rating': 'mean',
        'Outlet_Age': 'first', 'Tier_Num': 'first', 'Size_Num': 'first'}).round(2)
    of.columns = ['Total_Sales', 'Avg_Sale', 'Txn_Count', 'Sales_Vol', 'Avg_Rating', 'Age', 'Tier', 'Size']
    of = of.reset_index()
    Xc = StandardScaler().fit_transform(of[['Total_Sales', 'Avg_Sale', 'Txn_Count', 'Avg_Rating', 'Age', 'Tier', 'Size']])
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    of['Cluster'] = km.fit_predict(Xc)
    pca = PCA(n_components=2)
    Xp = pca.fit_transform(Xc)
    of['PCA1'], of['PCA2'] = Xp[:, 0], Xp[:, 1]
    labels = {0: 'High Performers', 1: 'Stable', 2: 'Growth', 3: 'Low Performers'}
    of['Segment'] = of['Cluster'].map(labels)

    st.dataframe(of[['Outlet_Identifier', 'Total_Sales', 'Segment']].sort_values('Total_Sales', ascending=False), use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(Xp[:, 0], Xp[:, 1], c=of['Cluster'], cmap='viridis', s=of['Total_Sales'] / 200, alpha=0.7)
    for _, r in of.iterrows():
        ax.annotate(r['Outlet_Identifier'], (r['PCA1'], r['PCA2']), fontsize=9, ha='center', va='bottom')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    st.pyplot(fig)

elif page == "Forecasting":
    st.subheader("Sales Forecast (Synthetic Data)")
    np.random.seed(42)
    n_months = 36
    ts = pd.DataFrame({
        'ds': pd.date_range('2022-01-01', periods=n_months, freq='ME'),
        'y': np.cumsum(np.random.normal(0, 100, n_months)) + 5000 + np.sin(np.linspace(0, 6 * np.pi, n_months)) * 300 + np.random.normal(0, 50, n_months)
    })
    ts['y'] = ts['y'].clip(lower=4000)

    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    ets = ExponentialSmoothing(ts['y'], seasonal_periods=12, trend='add', seasonal='mul', initialization_method='estimated').fit()
    fc = ets.forecast(12)
    fd = pd.date_range(ts['ds'].iloc[-1] + pd.DateOffset(months=1), periods=12, freq='ME')

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(ts['ds'], ts['y'], color=colors[0], lw=2, label='Historical')
    ax.plot(fd, fc, color=colors[2], lw=2, ls='--', label='Forecast')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title('12-Month Holt-Winters Forecast')
    st.pyplot(fig)

    fc_df = pd.DataFrame({'Date': fd, 'Forecast': fc.values.round(2)})
    st.dataframe(fc_df, use_container_width=True)

elif page == "What-If":
    st.subheader("What-If Scenario Simulator")
    price_pct = st.slider("Price increase % (high-rated items)", 0, 30, 10)
    vis_pct = st.slider("Visibility increase % (low-visibility items)", 0, 50, 20)

    hr = df[df['Rating'] >= 4.0]
    price_impact = hr['Sales'].sum() * (price_pct / 100) * 0.5
    lv = df[df['Item_Visibility'] < df['Item_Visibility'].median()]
    vis_impact = lv['Sales'].sum() * (vis_pct / 100) * 0.3
    bundle_impact = df['Sales'].sum() * 0.05

    impacts = pd.DataFrame({
        'Scenario': [f'+{price_pct}% price (high rated)', f'+{vis_pct}% visibility (low)', 'Bundle cross-sell'],
        'Impact ($)': [f'${price_impact:,.0f}', f'${vis_impact:,.0f}', f'${bundle_impact:,.0f}'],
        'Confidence': ['Medium', 'High', 'Medium-High']
    })
    st.dataframe(impacts, use_container_width=True)
    total_upside = price_impact + vis_impact + bundle_impact
    st.metric("Total Upside", f"${total_upside:,.0f}")
