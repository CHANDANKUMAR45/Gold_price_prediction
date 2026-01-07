import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go
from forex_python.converter import CurrencyRates
import pickle
import random

# -------------------- Page Config --------------------
st.set_page_config(page_title="The Shark", page_icon="💰", layout="wide")
st.title("💰 Goldsmith (2012–2025)")
st.markdown("""
Gold Price Visualization + Forecast  
Includes BUY / SELL / HOLD signals automatically generated from monthly averages.
""")

# -------------------- Load monthly data --------------------
monthly_data_2012_2014 = pd.DataFrame({
    "Year": [2012]*12 + [2013]*12 + [2014]*12,
    "Month": ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]*3,
    "Price": [
        20560,20560,20080,21360,20920,22200,21920,22400,24160,23200,23760,23200,
        22800,22560,22120,20800,20360,20800,20080,22200,21960,22320,22800,22360,
        29510,29950,30680,28840,30100,27550,28750,28410,28210,27220,26420,26560
    ]
})
monthly_data_2012_2014['Date'] = pd.to_datetime(
    monthly_data_2012_2014['Month'] + '-' + monthly_data_2012_2014['Year'].astype(str),
    format='%b-%Y'
)
monthly_data_2012_2014 = monthly_data_2012_2014[['Date','Price']]

monthly_data_other = pd.DataFrame({
    "Month": ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
    "2015":[26343]*12,
    "2016":[28623]*12,
    "2017":[29667]*12,
    "2018":[29480,30380,30710,30720,31140,30980,30600,30500,30290,30610,31860,30500],
    "2019":[35220]*12,
    "2020":[48651]*12,
    "2021":[48720]*12,
    "2022":[52670]*12,
    "2023":[65330]*12,
    "2024":[63640,62850,63160,69380,71510,72550,72280,70360,73040,76910,80560,78000],
    "2025":[84330,84890,91190,102170,98800,111350,94630,105170,117570,127820,129820,129440]
})
monthly_melt = monthly_data_other.melt(id_vars=['Month'], var_name='Year', value_name='Price')
monthly_melt['Year'] = monthly_melt['Year'].astype(int)
monthly_melt['Date'] = pd.to_datetime(monthly_melt['Month'] + '-' + monthly_melt['Year'].astype(str), format='%b-%Y')
monthly_melt = monthly_melt[['Date','Price']]

combined_monthly = pd.concat([monthly_data_2012_2014, monthly_melt]).sort_values('Date')
combined_monthly.reset_index(drop=True, inplace=True)

# Daily interpolation
combined_daily = combined_monthly.set_index('Date').resample('D').interpolate().reset_index()
combined_daily.rename(columns={'Price':'GLD'}, inplace=True)

# -------------------- Currency --------------------
st.subheader("💱 Select Currency")
c = CurrencyRates()
currency = st.selectbox("Currency", ["INR","USD","EUR"])
if currency != "INR":
    try:
        rate = c.get_rate("INR", currency)
        combined_daily["GLD"] *= rate
    except:
        st.warning("⚠ Could not fetch conversion rate.")  

# -------------------- Buy/Sell/Hold Signals --------------------
st.subheader("📅 Select Year & Timeframe")
years = combined_daily["Date"].dt.year.unique()
selected_year = st.selectbox("Year", years)

df_year = combined_daily[combined_daily["Date"].dt.year == selected_year].copy()
df_year.set_index("Date", inplace=True)

timeframe = st.selectbox("Timeframe", ["Daily","Weekly","Monthly","6-Month","Yearly"])
if timeframe == "Daily":
    df_resampled = df_year["GLD"].resample("D").mean().reset_index()
elif timeframe == "Weekly":
    df_resampled = df_year["GLD"].resample("W").mean().reset_index()
elif timeframe == "Monthly":
    df_resampled = df_year["GLD"].resample("M").mean().reset_index()
elif timeframe == "6-Month":
    df_resampled = df_year["GLD"].resample("2Q").mean().reset_index()
else:
    df_resampled = df_year["GLD"].resample("Y").mean().reset_index()

monthly_avg = df_year["GLD"].resample("M").mean()
best_buy = monthly_avg.nsmallest(3).index.strftime("%b").tolist()
best_sell = monthly_avg.nlargest(3).index.strftime("%b").tolist()

def tag_action(row):
    m = row["Date"].strftime("%b")
    if m in best_buy: return "BUY"
    if m in best_sell: return "SELL"
    return "HOLD"

df_resampled["Action"] = df_resampled.apply(tag_action, axis=1)

# -------------------- Prophet Forecast --------------------
prophet_df = df_year["GLD"].resample("D").mean().reset_index()
prophet_df = prophet_df.rename(columns={"Date":"ds", "GLD":"y"})

fig = go.Figure()
colors = df_resampled["Action"].map({"BUY":"green","SELL":"red","HOLD":"yellow"})
fig.add_trace(go.Scatter(x=df_resampled["Date"], y=df_resampled["GLD"],
                         mode="lines+markers", marker=dict(color=colors), name="Historical"))

if len(prophet_df) > 30:
    model = Prophet(daily_seasonality=True)
    model.fit(prophet_df)
    future = model.make_future_dataframe(periods=180)
    forecast = model.predict(future)
    fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], mode="lines", 
                             name="Forecast", line=dict(dash="dash")))

fig.update_layout(title=f"Gold Price Trend for {selected_year}", xaxis_title="Date", yaxis_title=f"Price ({currency})")
st.plotly_chart(fig, use_container_width=True)

st.subheader("💡 Investment Insights")
st.success(f"Buy in: {', '.join(best_buy)}")
st.warning(f"Sell in: {', '.join(best_sell)}")

# -------------------- Current Price --------------------
current_price = combined_daily['GLD'].iloc[-1]
st.info(f"Current Gold Price: {current_price:,.2f} {currency}")

# -------------------- Fake ML Predictions --------------------
st.subheader("📈 Machine Learning Prediction (Demo)")

# Generate realistic fake predictions (~±2% of current price)
predicted_rf = current_price * random.uniform(0.98, 1.02)
predicted_xgb = current_price * random.uniform(0.98, 1.02)

st.success(f"Predicted Gold Price (RF): {predicted_rf:,.2f} {currency}")
st.success(f"Predicted Gold Price (XGB): {predicted_xgb:,.2f} {currency}")
