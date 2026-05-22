# Amazon E-Commerce Performance Dashboard

This is a premium, Amazon-style business intelligence dashboard built with Streamlit, Plotly, Pandas, and scikit-learn.

## Features
- **Executive Overview**: High-level KPIs and trends.
- **Sales Performance**: Deep dive into revenue, orders, and category contribution.
- **Product Analytics**: Product profitability and KMeans clustering for performance segmentation.
- **Customer Analytics**: Customer segmentation using KMeans to identify premium, frequent, and at-risk buyers.
- **Returns & Refunds**: Insights into return reasons and operational risks.
- **Marketing Analytics**: ROAS, ACOS, and campaign efficiency.
- **Forecasting**: Simple linear regression for revenue forecasting and anomaly detection.
- **Data Explorer**: Interactive dataframe viewer and CSV downloader.

## Dataset
This dashboard uses a synthetic e-commerce dataset for portfolio and demonstration purposes only. The dataset includes orders, products, customers, returns, ad campaigns, and monthly targets.

*Disclaimer: The dataset is synthetic and for portfolio/demo use only.*

## How to run locally
1. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## How to deploy online
1. Push this repository to GitHub.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click "New app", select your repository, branch, and set the Main file path to `app.py`.
4. Click "Deploy".
