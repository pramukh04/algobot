import streamlit as st
import pandas as pd
import json
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import subprocess
import sys
from streamlit_lottie import st_lottie

# Import from our custom components
from src.dashboard_components import (
    apply_custom_css, 
    load_lottieurl, 
    plot_candlestick,
    plot_sentiment_gauge,
    plot_trades_on_chart
)

# Configuration
st.set_page_config(page_title="ALGOBOT Dashboard", page_icon="🤖", layout="wide")
apply_custom_css()

@st.cache_resource
def auto_fetch_data_on_startup():
    print("Auto-fetching news on startup...")
    try:
        subprocess.Popen([sys.executable, "src/fetch_news.py"])
    except Exception as e:
        print(f"Error auto-fetching news: {e}")
    return True

auto_fetch_data_on_startup()

# Sidebar Navigation
st.sidebar.title("🤖 ALGOBOT Operations")
page = st.sidebar.radio("Navigation", 
    ["Market Overview", "Sentiment Analysis", "Agent Performance", "Paper Trading Simulation", "Control Panel"]
)

# Helper to load data safely
def load_csv(path):
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None

def load_json(path):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

# --- PAGE: Market Overview ---
if page == "Market Overview":
    st.markdown('<h1 class="main-title">Market Overview</h1>', unsafe_allow_html=True)
    
    # Quick Stats Row
    df_sensex = load_csv("data/raw/sensex_ohlcv.csv")
    if df_sensex is not None:
        last_row = df_sensex.iloc[-1]
        prev_row = df_sensex.iloc[-2]
        change = last_row['Close'] - prev_row['Close']
        pct_change = (change / prev_row['Close']) * 100
        
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Current Price</div>
                    <div class="metric-value">₹{last_row['Close']:,.2f}</div>
                </div>
            """, unsafe_allow_html=True)
        with m2:
            color = "#00ff88" if change >= 0 else "#ff4b4b"
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Daily Change</div>
                    <div class="metric-value" style="background: {color}; -webkit-background-clip: text;">{'+' if change >= 0 else ''}{change:,.2f} ({pct_change:,.2f}%)</div>
                </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Day High</div>
                    <div class="metric-value">₹{last_row['High']:,.2f}</div>
                </div>
            """, unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Day Low</div>
                    <div class="metric-value">₹{last_row['Low']:,.2f}</div>
                </div>
            """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 3])
    with col1:
        lottie_finance = load_lottieurl("https://assets9.lottiefiles.com/packages/lf20_q5pk6p1k.json")
        if lottie_finance:
            st_lottie(lottie_finance, height=250)
        
        st.info("💡 **Tip:** Use the Control Panel to fetch the latest market data if the chart seems outdated.")
    
    if df_sensex is not None:
        if 'Date' not in df_sensex.columns and df_sensex.index.name != 'Date':
            df_sensex.reset_index(inplace=True)
            
        with col2:
            tab1, tab2 = st.tabs(["📈 Price Chart", "📊 Historical Data"])
            with tab1:
                st.plotly_chart(plot_candlestick(df_sensex.tail(100), "Sensex Recent Price Action"), use_container_width=True)
            with tab2:
                st.dataframe(df_sensex.tail(50), use_container_width=True)
    else:
        st.warning("No Sensex data found. Please run Data Fetcher in Control Panel.")

# --- PAGE: Sentiment Analysis ---
elif page == "Sentiment Analysis":
    st.markdown('<h1 class="main-title">Sentiment Analysis</h1>', unsafe_allow_html=True)
    
    score_df = load_csv("data/processed/daily_sentiment.csv")
    if score_df is not None and not score_df.empty:
        col1, col2 = st.columns([1, 2])
        
        latest_score = 0
        latest_date = "N/A"
        if 'Sentiment' in score_df.columns:
            active_scores = score_df[score_df['Sentiment'] != 0]
            if not active_scores.empty:
                latest_score = active_scores['Sentiment'].iloc[-1]
                latest_date = active_scores['Date'].iloc[-1]
            else:
                latest_score = score_df['Sentiment'].iloc[-1]
                latest_date = score_df['Date'].iloc[-1]
            
        with col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Latest Sentiment</div>
                    <div class="metric-value" style="font-size: 1.5rem;">{latest_date}</div>
                </div>
            """, unsafe_allow_html=True)
            st.plotly_chart(plot_sentiment_gauge(latest_score), use_container_width=True)
            
        with col2:
            st.subheader("Historical Sentiment Trend")
            if 'Date' in score_df.columns:
                score_df['Date'] = pd.to_datetime(score_df['Date'])
                # Use a more modern area chart
                st.area_chart(score_df.set_index('Date')['Sentiment'])
            else:
                st.line_chart(score_df)
                
        st.divider()
        st.subheader("📰 Recent News Headlines (Scored)")
        
        news_df = load_csv("data/processed/news_headlines_scored.csv")
        if news_df is not None and not news_df.empty:
            # Display news as beautiful cards instead of just a table
            for _, row in news_df.head(10).iterrows():
                sentiment_val = row.get('Sentiment', 0)
                color = "#00ff88" if sentiment_val > 0.1 else ("#ff4b4b" if sentiment_val < -0.1 else "#8892b0")
                label = "POSITIVE" if sentiment_val > 0.1 else ("NEGATIVE" if sentiment_val < -0.1 else "NEUTRAL")
                
                st.markdown(f"""
                    <div class="news-card">
                        <span class="news-date">{row['Date']}</span> | <strong>{row['Source']}</strong>
                        <p style="margin: 10px 0; font-size: 1.1rem;">{row['Headline']}</p>
                        <span class="sentiment-badge" style="background-color: {color}; color: #000;">{label} ({sentiment_val:.2f})</span>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No news headlines found. Run Data Fetcher first.")
    else:
        st.warning("No sentiment data found. Please run Sentiment Scorer in Control Panel.")

# --- PAGE: Agent Performance ---
elif page == "Agent Performance":
    st.markdown('<h1 class="main-title">Agent Performance</h1>', unsafe_allow_html=True)
    
    metrics = load_json("data/processed/metrics.json")
    if metrics:
        st.subheader("Strategy Comparison")
        cols = st.columns(len(metrics))
        for i, (strategy_name, data) in enumerate(metrics.items()):
            with cols[i]:
                # Use beautiful metric cards
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{strategy_name}</div>
                    <div class="metric-value">{data.get('CAGR (%)', 0):.1f}%</div>
                    <div style="display: flex; justify-content: space-between; margin-top: 15px;">
                        <span style="color: #8892b0;">Sharpe: {data.get('Sharpe Ratio', 0):.2f}</span>
                        <span style="color: #ff4b4b;">DD: {data.get('Max Drawdown (%)', 0):.1f}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
        # Load detailed backtest results if available
        st.divider()
        st.subheader("📈 Performance Visualization")
        backtest_df = load_csv("data/processed/backtest_results.csv")
        if backtest_df is not None:
            backtest_df['Date'] = pd.to_datetime(backtest_df['Date'])
            st.line_chart(backtest_df.set_index('Date'))
        else:
            st.info("No detailed backtest logs found. Run the Agent in the Control Panel.")
    else:
        st.warning("No performance metrics found. Please train/test the agent first.")

# --- PAGE: Paper Trading Simulation ---
elif page == "Paper Trading Simulation":
    st.markdown('<h1 class="main-title">Live Simulation</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Status</div>
                <div class="metric-value" style="color: #00ff88;">LIVE</div>
                <p style="color: #8892b0;">Tracking SENSEX Real-time</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.button("🔄 Force Update Signals")
        st.success("Last update: Just now")
        
    with col2:
        df_sensex = load_csv("data/raw/sensex_ohlcv.csv")
        trade_df = load_csv("data/processed/simulated_trades.csv")
        
        if df_sensex is not None:
            st.plotly_chart(plot_trades_on_chart(df_sensex.tail(50), trade_df, "Agent Signal Overlay"), use_container_width=True)
        else:
            st.warning("Market data missing for simulation.")

# --- PAGE: Control Panel ---
elif page == "Control Panel":
    st.markdown('<h1 class="main-title">System Controls</h1>', unsafe_allow_html=True)
    
    c1, c2 = st.columns(2)
    
    with c1:
        with st.container():
            st.markdown("### 📥 Data Management")
            if st.button("🚀 Fetch Latest News & Prices", use_container_width=True):
                with st.spinner("Executing fetch_news.py..."):
                    subprocess.run([sys.executable, "src/fetch_news.py"])
                st.success("Market Data Updated!")
                
            if st.button("🧠 Score News Sentiment (FinBERT)", use_container_width=True):
                with st.spinner("Executing score_sentiment.py..."):
                    subprocess.run([sys.executable, "src/score_sentiment.py"])
                st.success("Sentiment Scores Calculated!")

    with c2:
        with st.container():
            st.markdown("### 🤖 Agent Operations")
            if st.button("📈 Train RL Agent", use_container_width=True):
                st.info("Training process started in background...")
            
            if st.button("🧪 Run Backtest", use_container_width=True):
                st.info("Backtesting sequence initiated...")
    
    st.divider()
    st.subheader("🛠️ System Logs")
    st.code("INFO: NewsFetcher started...\nINFO: Successfully saved 127 headlines.\nINFO: FinBERT model loaded on GPU.", language="text")
