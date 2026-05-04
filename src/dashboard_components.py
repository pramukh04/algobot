import streamlit as st
import plotly.graph_objects as go
import requests
import pandas as pd

def apply_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;700&display=swap');
        
        :root {
            --bg-color: #0e1117;
            --secondary-bg: #1e2129;
            --accent-color: #00d2ff;
            --text-color: #fafafa;
            --success-color: #00ff88;
            --error-color: #ff4b4b;
        }

        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-color);
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #11141b !important;
            border-right: 1px solid rgba(255, 255, 255, 0.1);
        }

        /* Metric cards */
        .metric-card {
            background: linear-gradient(135deg, #1e2129 0%, #161920 100%);
            padding: 24px;
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.05);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            transition: all 0.3s ease;
            margin-bottom: 20px;
        }
        
        .metric-card:hover {
            transform: translateY(-5px);
            border-color: var(--accent-color);
            box-shadow: 0 12px 40px 0 rgba(0, 210, 255, 0.15);
        }

        .metric-value {
            font-size: 2rem;
            font-weight: 800;
            margin: 10px 0;
            background: linear-gradient(90deg, #fff, #00d2ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .metric-label {
            font-size: 0.9rem;
            color: #8892b0;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 600;
        }

        /* News cards */
        .news-card {
            background-color: var(--secondary-bg);
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid var(--accent-color);
            margin-bottom: 12px;
        }

        .news-date {
            font-size: 0.8rem;
            color: #8892b0;
            font-family: 'JetBrains Mono', monospace;
        }

        .sentiment-badge {
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
        }

        /* Tabs and Buttons */
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px;
            background-color: transparent;
        }

        .stTabs [data-baseweb="tab"] {
            height: 50px;
            white-space: pre-wrap;
            background-color: transparent;
            border-radius: 4px;
            color: #8892b0;
            font-weight: 600;
        }

        .stTabs [aria-selected="true"] {
            color: var(--accent-color) !important;
            border-bottom-color: var(--accent-color) !important;
        }

        h1, h2, h3 {
            font-weight: 800 !important;
            letter-spacing: -0.5px;
        }
        
        .main-title {
            font-size: 3rem !important;
            background: linear-gradient(90deg, #00d2ff 0%, #3a7bd5 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 1rem !important;
        }
        </style>
    """, unsafe_allow_html=True)

def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

def plot_candlestick(df: pd.DataFrame, title="Market Price"):
    fig = go.Figure(data=[go.Candlestick(x=df['Date'] if 'Date' in df.columns else df.index,
                open=df['Open'],
                high=df['High'],
                low=df['Low'],
                close=df['Close'],
                increasing_line_color= '#00ff88', decreasing_line_color= '#ff4b4b')])

    fig.update_layout(
        title=dict(text=title, font=dict(size=20, color='#00d2ff', family='Inter')),
        xaxis_title="Date",
        yaxis_title="Price (INR)",
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis_rangeslider_visible=False,
        margin=dict(t=50, b=50, l=50, r=50),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
    )
    return fig

def plot_sentiment_gauge(score: float):
    # Score between -1 (Negative) and 1 (Positive)
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Market Sentiment", 'font': {'size': 18, 'color': '#8892b0'}},
        gauge = {
            'axis': {'range': [-1, 1], 'tickwidth': 1, 'tickcolor': "#8892b0"},
            'bar': {'color': "#00d2ff"},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "rgba(255,255,255,0.1)",
            'steps': [
                {'range': [-1, -0.2], 'color': "rgba(255, 75, 75, 0.3)"},
                {'range': [-0.2, 0.2], 'color': "rgba(136, 146, 176, 0.2)"},
                {'range': [0.2, 1], 'color': "rgba(0, 255, 136, 0.3)"}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': score
            }
        }
    ))
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=300,
        margin=dict(t=30, b=0, l=30, r=30)
    )
    return fig

def plot_trades_on_chart(df: pd.DataFrame, trade_df: pd.DataFrame, title="Paper Trading Simulation"):
    """
    Plots the candlestick chart and overlays the trade signals.
    """
    fig = go.Figure()
    
    # Base Candlestick
    fig.add_trace(go.Candlestick(
        x=df['Date'],
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        increasing_line_color='cyan', 
        decreasing_line_color='magenta',
        name='SENSEX'
    ))

    if trade_df is not None and not trade_df.empty:
        # Find transition points (where position changes)
        # Shift position state to find when it changes
        trade_df['Prev_State'] = trade_df['Position_State'].shift(1).fillna(0)
        
        # Open Longs: Transition from anything to 1
        longs = trade_df[(trade_df['Position_State'] == 1) & (trade_df['Prev_State'] != 1)]
        # Open Shorts: Transition from anything to -1
        shorts = trade_df[(trade_df['Position_State'] == -1) & (trade_df['Prev_State'] != -1)]
        # Flat / Close: Transition from 1/-1 to 0
        closes = trade_df[(trade_df['Position_State'] == 0) & (trade_df['Prev_State'] != 0)]

        fig.add_trace(go.Scatter(
            x=longs['Date'], y=longs['Price'],
            mode='markers',
            marker=dict(symbol='triangle-up', size=15, color='green', line=dict(width=2, color='DarkSlateGrey')),
            name='BUY / LONG'
        ))
        
        fig.add_trace(go.Scatter(
            x=shorts['Date'], y=shorts['Price'],
            mode='markers',
            marker=dict(symbol='triangle-down', size=15, color='red', line=dict(width=2, color='DarkSlateGrey')),
            name='SELL / SHORT'
        ))
        
        fig.add_trace(go.Scatter(
            x=closes['Date'], y=closes['Price'],
            mode='markers',
            marker=dict(symbol='x', size=10, color='yellow', line=dict(width=1, color='DarkSlateGrey')),
            name='CLOSE / FLAT'
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis_rangeslider_visible=False,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    return fig

