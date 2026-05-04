document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initLottie();

    // Initialize first page
    initMarketOverview();
});

function initNavigation() {
    const navBtns = document.querySelectorAll('.nav-btn');
    const sections = document.querySelectorAll('.page-section');
    const pageTitle = document.getElementById('page-title');

    navBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            navBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            const targetId = btn.getAttribute('data-target');

            sections.forEach(sec => {
                if (sec.id === targetId) {
                    sec.classList.remove('hidden');
                    sec.classList.add('active');
                } else {
                    sec.classList.remove('active');
                    sec.classList.add('hidden');
                }
            });

            pageTitle.innerText = btn.innerText.trim();

            // Trigger initializers
            if (targetId === 'market-overview') initMarketOverview();
            else if (targetId === 'sentiment-analysis') initSentimentAnalysis();
            else if (targetId === 'agent-performance') initAgentPerformance();
            else if (targetId === 'paper-trading') initPaperTrading();
        });
    });
}

function initLottie() {
    if (typeof lottie !== 'undefined') {
        const container = document.getElementById('finance-lottie');
        if (container && container.innerHTML === '') {
            lottie.loadAnimation({
                container: container,
                renderer: 'svg',
                loop: true,
                autoplay: true,
                path: 'https://assets9.lottiefiles.com/packages/lf20_q5pk6p1k.json'
            });
        }
    }
}

// Data Fetching Helper
async function fetchData(filename) {
    try {
        const res = await fetch(`/api/data/${filename}`);
        if (!res.ok) throw new Error('Network response was not ok');
        const json = await res.json();
        if (json.status === 'success') {
            return json.data;
        }
    } catch (e) {
        console.error(`Error fetching ${filename}:`, e);
    }
    return null;
}

// === PAGE INITIALIZERS ===

let marketLoaded = false;

async function initMarketOverview() {
    if (marketLoaded) return;
    const data = await fetchData('sensex_ohlcv.csv');
    const chartContainer = document.getElementById('sensex-price-chart');
    if (!data || data.length === 0) {
        chartContainer.innerHTML = '<div class="loader">No Data Available. Run Data Fetcher.</div>';
        return;
    }

    chartContainer.innerHTML = ''; // clear loader

    const dates = data.map(d => d.Date || d.index);
    const opens = data.map(d => d.Open);
    const highs = data.map(d => d.High);
    const lows = data.map(d => d.Low);
    const closes = data.map(d => d.Close);

    const trace = {
        x: dates,
        close: closes,
        high: highs,
        low: lows,
        open: opens,
        type: 'candlestick',
        xaxis: 'x',
        yaxis: 'y',
        name: 'Sensex'
    };

    const layout = {
        title: 'BSE Sensex Candlestick Chart',
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { color: '#e2e8f0' },
        xaxis: {
            title: 'Date',
            showgrid: false,
            color: '#94a3b8'
        },
        yaxis: {
            title: 'Price (INR)',
            showgrid: true,
            gridcolor: '#334155',
            color: '#94a3b8'
        },
        margin: { l: 50, r: 20, t: 40, b: 40 }
    };

    Plotly.newPlot('sensex-price-chart', [trace], layout, { responsive: true });

    marketLoaded = true;
}

let sentimentLoaded = false;
async function initSentimentAnalysis() {
    if (sentimentLoaded) return;
    const data = await fetchData('daily_sentiment.csv');
    const gaugeContainer = document.getElementById('sentiment-gauge-chart');
    const trendContainer = document.getElementById('sentiment-trend-chart');

    if (!data || data.length === 0) {
        gaugeContainer.innerHTML = '<div class="loader">No sentiment data.</div>';
        trendContainer.innerHTML = '<div class="loader">No sentiment data.</div>';
        return;
    }

    gaugeContainer.innerHTML = '';
    trendContainer.innerHTML = '';

    const dates = data.map(d => d.Date || d.index);
    const scores = data.map(d => d.Compound !== undefined ? d.Compound : d.sentiment);
    const latestScore = scores[scores.length - 1];

    // Gauge Chart
    var gaugeData = [{
        type: "indicator", mode: "gauge+number",
        value: latestScore,
        title: { text: "Average Daily Score", font: { size: 14 } },
        gauge: {
            axis: { range: [-1, 1], tickcolor: "white" },
            bar: { color: "#3b82f6" },
            steps: [
                { range: [-1, -0.3], color: "#ef4444" },
                { range: [-0.3, 0.3], color: "#475569" },
                { range: [0.3, 1], color: "#10b981" }
            ]
        }
    }];

    var layoutGauge = {
        margin: { t: 25, b: 25, l: 25, r: 25 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#e2e8f0' }
    };
    Plotly.newPlot('sentiment-gauge-chart', gaugeData, layoutGauge, { responsive: true });

    // Trend Chart
    var trendTrace = {
        x: dates, y: scores, type: 'scatter', mode: 'lines+markers',
        line: { color: '#8b5cf6', width: 2 }
    };
    var layoutTrend = {
        paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 10, l: 40, r: 10, b: 30 },
        font: { color: '#e2e8f0' },
        xaxis: { gridcolor: '#333' }, yaxis: { gridcolor: '#333' }
    };
    Plotly.newPlot('sentiment-trend-chart', [trendTrace], layoutTrend, { responsive: true });

    // FETCH AND RENDER NEWS HEADLINES
    const newsData = await fetchData('news_headlines.csv');
    const tableBody = document.querySelector('#news-table tbody');
    if (newsData && newsData.length > 0 && tableBody) {
        tableBody.innerHTML = '';
        // show last 20 headlines, latest first
        const recentNews = newsData.slice(-20).reverse();
        recentNews.forEach(n => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>${n.Date || n.published || '-'}</td>
                <td>${n.Headline || n.Title || n.title || '-'}</td>
                <td>${n.Source || n.source || '-'}</td>
            `;
            tableBody.appendChild(tr);
        });
    } else if (tableBody) {
        tableBody.innerHTML = '<tr><td colspan="3" style="text-align:center;">No news data found. Run Data Fetcher first.</td></tr>';
    }

    sentimentLoaded = true;
}

let perfLoaded = false;
async function initAgentPerformance() {
    if (perfLoaded) return;
    const metrics = await fetchData('metrics.json');
    const trades = await fetchData('ppo_trade_log.csv');

    const cardsContainer = document.getElementById('metrics-cards-container');
    const tableBody = document.querySelector('#trade-log-table tbody');

    if (metrics) {
        cardsContainer.innerHTML = '';
        for (const [strategy, m] of Object.entries(metrics)) {
            const html = `
                <div class="metric-card">
                    <h3>${strategy}</h3>
                    <p>CAGR: ${m['CAGR (%)'] ? m['CAGR (%)'].toFixed(2) : '0'}%</p>
                    <p>Sharpe: ${m['Sharpe Ratio'] ? m['Sharpe Ratio'].toFixed(2) : '0'}</p>
                    <p>Max DD: ${m['Max Drawdown (%)'] ? m['Max Drawdown (%)'].toFixed(2) : '0'}%</p>
                </div>
            `;
            cardsContainer.insertAdjacentHTML('beforeend', html);
        }
    } else {
        cardsContainer.innerHTML = '<p>No metrics found. Run Evaluate Agent.</p>';
    }

    if (trades && trades.length > 0) {
        tableBody.innerHTML = '';
        // Show last 20 trades reversed (latest first)
        const recentTrades = trades.slice(-20).reverse();
        recentTrades.forEach(t => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>${t.Step || t.step || '-'}</td>
                <td>${t.Date || t.date || '-'}</td>
                <td><span class="${t.Action === 1 ? 'text-green' : (t.Action === -1 || t.Action === 2 ? 'text-red' : '')}">${t.Action === 1 ? 'BUY' : (t.Action === 0 ? 'HOLD' : 'SELL')}</span></td>
                <td>₹${parseFloat(t.Price || 0).toFixed(2)}</td>
                <td>${t.Shares || 0}</td>
                <td>₹${parseFloat(t.Balance || 0).toFixed(2)}</td>
                <td>₹${parseFloat(t['Net Worth'] || 0).toFixed(2)}</td>
            `;
            tableBody.appendChild(tr);
        });
    }

    perfLoaded = true;
}

let paperLoaded = false;

async function initPaperTrading() {
    if (paperLoaded) return;
    const dfData = await fetchData('master_dataset.csv');
    const tradesData = await fetchData('ppo_trade_log.csv');
    const container = document.getElementById('paper-trading-chart');

    if (!dfData || !tradesData) {
        container.innerHTML = '<div class="loader">Missing master_dataset or ppo_trade_log. Run Pipeline.</div>';
        return;
    }
    container.innerHTML = '';

    const numRows = 250;
    const sliceDf = dfData.slice(-numRows);

    const dates = sliceDf.map(d => d.Date.split(' ')[0]);
    const closes = sliceDf.map(d => d.Close);

    const startDate = new Date(dates[0]).getTime();
    const endDate = new Date(dates[dates.length - 1]).getTime();

    const buyDates = [];
    const buyPrices = [];
    const sellDates = [];
    const sellPrices = [];

    tradesData.forEach(t => {
        const dTime = new Date(t.Date).getTime();
        if (dTime >= startDate && dTime <= endDate) {
            const action = t.Action_Target !== undefined ? t.Action_Target : t.Action;
            if (action === 'LONG' || action === 1) { // BUY
                buyDates.push(t.Date.split(' ')[0]);
                buyPrices.push(t.Price);
            } else if (action === 'SHORT' || action === 2 || action === -1) { // SELL
                sellDates.push(t.Date.split(' ')[0]);
                sellPrices.push(t.Price);
            }
        }
    });

    const traceLine = {
        x: dates,
        y: closes,
        type: 'scatter',
        mode: 'lines',
        name: 'Sensex Close',
        line: { color: '#3b82f6', width: 2 }
    };

    const traceBuy = {
        x: buyDates,
        y: buyPrices,
        type: 'scatter',
        mode: 'markers',
        name: 'BUY',
        marker: { color: '#10b981', symbol: 'triangle-up', size: 12 }
    };

    const traceSell = {
        x: sellDates,
        y: sellPrices,
        type: 'scatter',
        mode: 'markers',
        name: 'SELL',
        marker: { color: '#ef4444', symbol: 'triangle-down', size: 12 }
    };

    const layout = {
        title: 'RL Agent Trades over Market Price',
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { color: '#e2e8f0' },
        xaxis: {
            title: 'Date',
            showgrid: false,
            color: '#94a3b8'
        },
        yaxis: {
            title: 'Price (INR)',
            showgrid: true,
            gridcolor: '#334155',
            color: '#94a3b8'
        },
        margin: { l: 50, r: 20, t: 40, b: 40 },
        hovermode: 'closest'
    };

    Plotly.newPlot('paper-trading-chart', [traceLine, traceBuy, traceSell], layout, { responsive: true });

    paperLoaded = true;
}

// === CONTROL PANEL LOGIC ===

async function runScript(scriptName, btnEl) {
    const termContainer = document.getElementById('terminal-output-container');
    const termBody = document.getElementById('terminal-body');
    const iconSpan = btnEl.querySelector('span');
    const originalIcon = iconSpan.innerHTML;

    termContainer.classList.remove('hidden');
    termBody.innerText = `[System] Executing ${scriptName}...\n`;

    // UI feedback
    iconSpan.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i>';
    btnEl.disabled = true;

    try {
        const res = await fetch(`/api/run-script/${scriptName}`, { method: 'POST' });
        const json = await res.json();

        const timestamp = new Date().toLocaleTimeString();
        if (json.status === 'success') {
            termBody.innerText += `[${timestamp}] SUCCESS\n${json.stdout}`;
        } else {
            termBody.innerText += `[${timestamp}] ERROR Status: ${json.status}\nMessage: ${json.message}\n${json.stderr || ''}`;
        }
    } catch (e) {
        termBody.innerText += `\n[System] Failed to execute request: ${e.message}`;
    }

    // Reset UI
    iconSpan.innerHTML = originalIcon;
    btnEl.disabled = false;

    // smooth scroll to terminal
    termContainer.scrollIntoView({ behavior: 'smooth' });
}

function closeTerminal() {
    document.getElementById('terminal-output-container').classList.add('hidden');
}
