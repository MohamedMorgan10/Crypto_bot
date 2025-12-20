import streamlit as st
import pandas as pd
import requests
import numpy as np
import time
import subprocess
import sys
from datetime import datetime

# --- AUTO-FIX: Dependency Check & Import ---
def install_and_import(package):
    try:
        __import__(package)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Ensure critical libraries are present
try:
    import gspread
    from oauth2client.service_account import ServiceAccountCredentials
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import MinMaxScaler
except ImportError:
    install_and_import("gspread")
    install_and_import("oauth2client")
    install_and_import("scikit-learn")
    import gspread
    from oauth2client.service_account import ServiceAccountCredentials
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import MinMaxScaler

# --- 1. Page Configuration ---
st.set_page_config(page_title="Crypto Bot Pro", page_icon="🚀", layout="wide")
st.title("🚀 Crypto Bot: Top 200 Scanner & AI Analyst")

# --- 2. Helper Functions (CRITICAL FIXES) ---
def safe_float(val):
    """
    Prevents ValueError crash by handling empty strings/None types.
    """
    if val is None or val == "":
        return 0.0
    try:
        clean_val = str(val).replace(",", "").strip()
        return float(clean_val)
    except (ValueError, TypeError):
        return 0.0

# --- 3. Database Connection (Cached) ---
if "gcp_service_account" not in st.secrets:
    st.error("❌ Critical Error: 'gcp_service_account' not found in Streamlit Secrets.")
    st.stop()

@st.cache_resource
def connect_to_sheet():
    try:
        scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
        creds_dict = dict(st.secrets["gcp_service_account"])
        creds = ServiceAccountCredentials.from_json_keyfile_dict(creds_dict, scope)
        client = gspread.authorize(creds)
        sheet = client.open("Crypto_Bot_Logger").sheet1
        return sheet
    except Exception as e:
        return None

sheet = connect_to_sheet()
if not sheet:
    st.error("❌ Database Connection Failed. Check Google Sheet name.")
    st.stop()

# --- 4. Constants & API Functions ---
COINGECKO_API_URL = "https://api.coingecko.com/api/v3/coins/markets"
SIMULATION_AMOUNT = 1000
RSI_PERIOD = 14

@st.cache_data(ttl=120)
def fetch_data_top_200():
    all_coins = []
    for page_num in [1, 2]:
        try:
            params = {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 100, "page": page_num, "sparkline": "true"}
            if page_num > 1: time.sleep(1.5)
            response = requests.get(COINGECKO_API_URL, params=params, timeout=10)
            if response.status_code == 200:
                all_coins.extend(response.json())
            elif response.status_code == 429:
                break
        except Exception:
            continue
    return all_coins

@st.cache_data(ttl=3600)
def fetch_fear_greed():
    try:
        url = "https://api.alternative.me/fng/?limit=1"
        data = requests.get(url, timeout=5).json()
        return int(data['data'][0]['value']), data['data'][0]['value_classification']
    except:
        return 50, "Neutral"

def calculate_rsi(prices):
    if len(prices) < RSI_PERIOD + 1: return 50
    series = pd.Series(prices)
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1/RSI_PERIOD, min_periods=RSI_PERIOD).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/RSI_PERIOD, min_periods=RSI_PERIOD).mean()
    rs = gain / loss
    rsi_val = 100 - (100 / (1 + rs)).iloc[-1]
    return 50 if pd.isna(rsi_val) else rsi_val

@st.cache_data(ttl=300)
def fetch_trending():
    try:
        url = "https://api.coingecko.com/api/v3/search/trending"
        return requests.get(url, timeout=5).json().get('coins', [])
    except:
        return []

def load_portfolio():
    try:
        return sheet.get_all_records()
    except:
        return []

def save_buy(trade_data):
    try:
        if not sheet.row_values(1):
            sheet.append_row(["buy_time", "coin", "symbol", "logo_url", "buy_price", "amount_coins", "initial_rsi", "status", "sell_price", "sell_time", "profit_usd"])
        
        sheet.append_row([
            str(trade_data['buy_time']), trade_data['coin'], trade_data['symbol'], trade_data['logo_url'],
            safe_float(trade_data['buy_price']), safe_float(trade_data['amount_coins']), safe_float(trade_data['initial_rsi']),
            "OPEN", "", "", ""
        ])
    except Exception as e:
        st.error(f"Save Error: {e}")

def save_sell(symbol, current_price):
    try:
        data = sheet.get_all_records()
        for i, row in enumerate(data):
            if str(row['symbol']) == symbol and row['status'] == 'OPEN':
                row_idx = i + 2 
                buy_price = safe_float(row['buy_price'])
                amount = safe_float(row['amount_coins'])
                profit = (amount * current_price) - (amount * buy_price)
                
                sheet.update_cell(row_idx, 8, "SOLD")
                sheet.update_cell(row_idx, 9, current_price)
                sheet.update_cell(row_idx, 10, str(datetime.now()))
                sheet.update_cell(row_idx, 11, profit)
                return True, profit
        return False, 0
    except Exception as e:
        st.error(f"Sell Error: {e}")
        return False, 0

# --- 5. Main App UI ---
st.sidebar.header("Strategy Settings")
buy_limit = st.sidebar.slider("Buy RSI <", 10, 50, 30)
sell_limit = st.sidebar.slider("Sell RSI >", 50, 90, 75)
auto_run = st.sidebar.checkbox("Auto-Run (60s)", value=False)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "⚡ Scanner", "💰 Portfolio", "📰 Market", "🧠 Auto Learn", "📊 Analytics", "🤖 Simulator"
])

# --- TAB 1: SCANNER ---
with tab1:
    if st.button("🚀 Scan Top 200 Coins", type="primary") or auto_run:
        with st.spinner("Analyzing market..."):
            market_data = fetch_data_top_200()
            if not market_data:
                st.warning("⚠️ Could not fetch market data. Try again later.")
            else:
                portfolio = load_portfolio()
                owned = [r['symbol'] for r in portfolio if r.get('status') == 'OPEN']
                scan_results = []
                buy_count, sell_count = 0, 0
                
                for coin in market_data:
                    sym = coin['symbol'].upper()
                    price = coin['current_price']
                    sparkline = coin.get('sparkline_in_7d', {}).get('price', [])
                    if not sparkline: continue
                    rsi = calculate_rsi(sparkline)
                    status = "WAIT"
                    
                    if rsi <= buy_limit and sym not in owned:
                        trade = {
                            "buy_time": datetime.now(), "coin": coin['name'], "symbol": sym, 
                            "logo_url": coin['image'], "buy_price": price, 
                            "amount_coins": SIMULATION_AMOUNT/price if price > 0 else 0, 
                            "initial_rsi": rsi
                        }
                        save_buy(trade)
                        owned.append(sym)
                        status = "BOUGHT"
                        buy_count += 1
                        st.toast(f"Bought {coin['name']}!", icon="🟢")
                    elif sym in owned and rsi >= sell_limit:
                        success, profit = save_sell(sym, price)
                        if success:
                            status = f"SOLD (${profit:.2f})"
                            if sym in owned: owned.remove(sym)
                            sell_count += 1
                            st.toast(f"Sold {coin['name']} for ${profit:.2f}", icon="💰")
                    elif sym in owned:
                        status = "HOLDING"
                    scan_results.append({"Logo": coin['image'], "Coin": coin['name'], "Price": price, "RSI": rsi, "Status": status})
                
                if buy_count: st.success(f"Bought {buy_count} new coins.")
                if sell_count: st.success(f"Sold {sell_count} coins.")
                
                df_res = pd.DataFrame(scan_results)
                if not df_res.empty:
                    st.dataframe(df_res, column_config={"Logo": st.column_config.ImageColumn("Logo"), "Price": st.column_config.NumberColumn(format="$%.4f"), "RSI": st.column_config.NumberColumn(format="%.1f")}, use_container_width=True)

# --- TAB 2: PORTFOLIO ---
with tab2:
    st.subheader("Your Trades")
    raw_data = load_portfolio()
    if not raw_data:
        st.info("No trades found.")
    else:
        market_data_port = fetch_data_top_200()
        price_map = {c['symbol'].upper(): c['current_price'] for c in market_data_port} if market_data_port else {}
        portfolio_table = []
        total_val, total_realized, total_unrealized = 0, 0, 0
        
        for row in raw_data:
            sym = str(row.get('symbol', '')).upper()
            status = row.get('status', 'CLOSED')
            buy_price = safe_float(row.get('buy_price'))
            amount = safe_float(row.get('amount_coins'))
            logo = row.get('logo_url', '')
            cur_price = price_map.get(sym, buy_price)
            profit = 0
            
            if status == "OPEN":
                val = amount * cur_price
                profit = val - (amount * buy_price)
                total_val += val
                total_unrealized += profit
            elif status == "SOLD":
                profit = safe_float(row.get('profit_usd'))
                total_realized += profit
            
            portfolio_table.append({"Logo": logo, "Coin": row.get('coin'), "Status": status, "Buy Price": buy_price, "Cur Price": cur_price if status == "OPEN" else 0, "Profit ($)": profit})
            
        total_all = total_realized + total_unrealized
        c1, c2, c3 = st.columns(3)
        c1.metric("Holdings Value", f"${total_val:,.2f}")
        c2.metric("Realized Profit", f"${total_realized:,.2f}")
        c3.metric("Total P/L", f"${total_all:,.2f}", delta=f"{total_all:,.2f}")
        st.dataframe(pd.DataFrame(portfolio_table), column_config={"Logo": st.column_config.ImageColumn("Logo"), "Profit ($)": st.column_config.NumberColumn(format="$%.2f")}, use_container_width=True)

# --- TAB 3: MARKET ---
with tab3:
    st.caption("Market data refreshes when you run a Scan.")
    trending = fetch_trending()
    if trending:
        st.subheader("🔥 Trending Now")
        t_list = [{"Logo": i['item']['small'], "Name": i['item']['name'], "Rank": i['item']['market_cap_rank']} for i in trending]
        st.dataframe(pd.DataFrame(t_list), column_config={"Logo": st.column_config.ImageColumn("Logo")}, hide_index=True)

# --- TAB 4: AUTO LEARN ---
with tab4:
    st.subheader("🧠 Deep Learning Strategy Optimizer")
    if st.button("🔄 Train AI Model", type="primary"):
        learn_data = load_portfolio()
        if not learn_data:
            st.warning("No data to learn from.")
        else:
            df_learn = pd.DataFrame(learn_data)
            closed = df_learn[df_learn['status'] == 'SOLD'].copy()
            if len(closed) < 5:
                st.warning(f"⚠️ Need at least 5 closed trades to train AI (Current: {len(closed)}).")
            else:
                with st.spinner("Training Neural Network..."):
                    closed['initial_rsi'] = closed['initial_rsi'].apply(safe_float)
                    closed['profit_usd'] = closed['profit_usd'].apply(safe_float)
                    X = closed[['initial_rsi']].values
                    y = closed['profit_usd'].values
                    mlp = MLPRegressor(hidden_layer_sizes=(10, 10), max_iter=1000, random_state=42)
                    mlp.fit(X, y)
                    st.success("✅ Model Trained!")
                    possible_rsi = np.linspace(10, 80, 71).reshape(-1, 1)
                    preds = mlp.predict(possible_rsi)
                    best_idx = np.argmax(preds)
                    c1, c2 = st.columns(2)
                    c1.metric("Optimal Buy RSI", f"{possible_rsi[best_idx][0]:.0f}")
                    c2.metric("Predicted Profit", f"${preds[best_idx]:.2f}")
                    st.line_chart(pd.DataFrame({"Predicted Profit": preds}, index=possible_rsi.flatten()))

# --- TAB 5: ANALYTICS ---
with tab5:
    st.subheader("📊 Performance")
    an_data = load_portfolio()
    if an_data:
        df_an = pd.DataFrame(an_data)
        for col in ['buy_price', 'amount_coins', 'profit_usd']:
            if col in df_an.columns:
                df_an[col] = df_an[col].apply(safe_float)
        closed_trades = df_an[df_an['status'] == 'SOLD']
        if not closed_trades.empty:
            st.bar_chart(closed_trades.groupby('symbol')['profit_usd'].sum())
            st.dataframe(closed_trades[['coin', 'buy_price', 'sell_price', 'profit_usd']], use_container_width=True)
        else:
            st.info("No closed trades to analyze yet.")

# --- TAB 6: SIMULATOR (MANUAL TRADER RESTORED) ---
with tab6:
    st.subheader("🤖 AI Analyst & Manual Simulator")
    
    # Ensure market data is loaded for the simulator dropdown
    if 'market_data' not in locals() or not market_data:
        market_data = fetch_data_top_200()

    if market_data:
        # --- A. Manual Simulator UI ---
        st.markdown("#### 🎮 Manual Trade Simulator")
        col_s1, col_s2, col_s3, col_s4 = st.columns([2, 1, 1, 1])
        
        with col_s1:
            coin_options = [f"{c['symbol'].upper()} - {c['name']}" for c in market_data]
            selected_option = st.selectbox("Select Coin to Buy", options=coin_options)
            selected_symbol = selected_option.split(" - ")[0]
            
        with col_s2:
            amount_val = st.number_input("Amount", min_value=1.0, value=100.0)
            
        with col_s3:
            amount_type = st.radio("Unit", ["USD", "Coins"])
            
        with col_s4:
            st.write("") 
            st.write("")
            if st.button("BUY NOW", type="primary"):
                coin_obj = next((c for c in market_data if c['symbol'].upper() == selected_symbol), None)
                if coin_obj:
                    price_now = coin_obj['current_price']
                    spark_sim = coin_obj.get('sparkline_in_7d', {}).get('price', [])
                    rsi_now = calculate_rsi(spark_sim) if spark_sim else 50
                    
                    if amount_type == "USD": 
                        coins_amt = amount_val / price_now if price_now > 0 else 0
                    else: 
                        coins_amt = amount_val
                        
                    trade = {
                        "buy_time": datetime.now(), "coin": coin_obj['name'], "symbol": selected_symbol, 
                        "logo_url": coin_obj['image'], "buy_price": price_now, 
                        "amount_coins": coins_amt, "initial_rsi": rsi_now
                    }
                    save_buy(trade)
                    st.success(f"✅ Manually Bought {coins_amt:.4f} {selected_symbol} @ ${price_now}")
                    time.sleep(1)
                    st.rerun()

        st.divider()
        
        # --- B. Active Manual Positions ---
        st.markdown("#### 📋 Active Simulator Trades")
        curr_portfolio = load_portfolio()
        open_manual = [p for p in curr_portfolio if p.get('status') == 'OPEN']
        
        if open_manual:
            price_map_sim = {c['symbol'].upper(): c['current_price'] for c in market_data}
            for trade in open_manual:
                sym = trade.get('symbol')
                buy_p = safe_float(trade.get('buy_price'))
                amt = safe_float(trade.get('amount_coins'))
                curr_p = price_map_sim.get(sym, buy_p)
                
                pl_val = (amt * curr_p) - (amt * buy_p)
                pl_pct = ((curr_p - buy_p) / buy_p) * 100 if buy_p > 0 else 0
                
                with st.container(border=True):
                    c1, c2, c3, c4 = st.columns([1, 2, 2, 1])
                    with c1: st.image(trade.get('logo_url', ''), width=40)
                    with c2: 
                        st.markdown(f"**{sym}**")
                        st.caption(f"Entry: ${buy_p:.4f}")
                    with c3: st.metric("P/L", f"${pl_val:.2f}", f"{pl_pct:.2f}%")
                    with c4:
                        if st.button("SELL", key=f"sell_{sym}_{trade.get('buy_time')}"):
                            save_sell(sym, curr_p)
                            st.success(f"Sold {sym}!")
                            time.sleep(0.5)
                            st.rerun()
        else:
            st.info("No active trades.")

    # --- C. AI Analysis Section (Existing) ---
    st.divider()
    st.subheader("🧠 AI Market Signals")
    
    if st.button("Run AI Analysis"):
        market_sim = fetch_data_top_200()
        if market_sim:
            f_val, _ = fetch_fear_greed()
            ai_results = []
            for coin in market_sim:
                spark = coin.get('sparkline_in_7d', {}).get('price', [])
                if not spark: continue
                rsi = calculate_rsi(spark)
                
                score = 0
                if rsi < 30: score += 40
                if f_val < 30: score += 30
                
                signal = "WAIT"
                if score > 60: signal = "STRONG BUY"
                elif score > 40: signal = "BUY"
                
                ai_results.append({
                    "Coin": coin['name'], "Price": coin['current_price'], 
                    "RSI": rsi, "AI Score": score, "Signal": signal
                })
            
            df_ai = pd.DataFrame(ai_results).sort_values("AI Score", ascending=False)
            st.dataframe(df_ai.head(20), use_container_width=True)

# --- Auto Run Logic ---
if auto_run:
    time.sleep(60)
    st.rerun()import streamlit as st

st.title("🎈 My new app")
st.write(
    "Let's start building! For help and inspiration, head over to [docs.streamlit.io](https://docs.streamlit.io/)."
)
