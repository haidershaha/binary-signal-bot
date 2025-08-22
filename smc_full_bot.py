import time
import yfinance as yf
import pandas as pd
import numpy as np
import requests
from datetime import datetime, time as dt_time, timedelta
import pytz
import re
import logging
import os  # <-- for environment variables

# ================= USER CONFIG =================
CRYPTO_PAIRS = ['BTC-USD', 'ETH-USD']  # 24/7 markets
FOREX_PAIRS = ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'GBPJPY=X', 'AUDUSD=X', 'AUDCAD=X']
COMMODITIES = ['GC=F']  # Gold futures (has trading hours)

# ================= TELEGRAM CONFIG =================
# Original hardcoded lines (commented for reference)
# TELEGRAM_TOKEN = '8431425005:AAE__LI4dZK693MQ7Z4gtqOWOSOEbFPWgqA'
# CHAT_ID = '6308166614'
# TELEGRAM_CHANNEL_ID = "-1002800174759"

# Use environment variables instead
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")
TELEGRAM_CHANNEL_ID = os.environ.get("TELEGRAM_CHANNEL_ID")

CONFIDENCE_THRESHOLD = 75  # set 80 or 90
SCAN_INTERVAL_SECONDS = 60
YF_PERIOD = '2d'   # increase to '5d' or '10d' if you want more 1m history (for EMA200)
DEBUG = True       # set False to reduce console logs

FOREX_OPEN_HOURS = (dt_time(17, 0), dt_time(16, 59))  # Forex: Sun 5PM - Fri 5PM EST
COMMODITY_HOURS = {
    'GC=F': {
        'timezone': 'America/Chicago',
        'sunday_open': dt_time(18, 0),  # 6PM CT Sunday
        'friday_close': dt_time(17, 15),  # 5:15PM CT Friday
        'daily_break': (dt_time(17, 15), dt_time(18, 0))  # Daily 45-min break
    }
}

LAST_SIGNALS = {}

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger("smc_bot")

# ================ UTILITIES ================
def get_ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def safe_float(value):
    try:
        if value is None:
            return None
        if hasattr(value, 'item'):
            return float(value.item())
        if hasattr(value, 'iloc'):
            return float(value.iloc[0])
        return float(value)
    except Exception:
        return None

def escape_md_v2(text: str) -> str:
    if text is None:
        return ""
    s = str(text)
    s = s.replace('\\', '\\\\')
    return re.sub(r'([_*\[\]()~`>#+\-=|{}.!])', r'\\\1', s)

def is_market_open(symbol):
    now = datetime.now(pytz.timezone('America/New_York'))
    if symbol in CRYPTO_PAIRS:
        return True
    if symbol in FOREX_PAIRS:
        if now.weekday() == 4 and now.time() >= FOREX_OPEN_HOURS[1]:
            return False
        if now.weekday() == 6 and now.time() < FOREX_OPEN_HOURS[0]:
            return False
        if now.weekday() == 5:
            return False
        return True
    if symbol in COMMODITIES:
        config = COMMODITY_HOURS[symbol]
        tz = pytz.timezone(config['timezone'])
        now_local = now.astimezone(tz)
        current_time = now_local.time()
        weekday = now_local.weekday()
        if weekday == 5:
            return False
        if weekday == 6:
            return current_time >= config['sunday_open']
        db_start, db_end = config['daily_break']
        if db_start <= current_time <= db_end:
            return False
        return True
    return True

def send_telegram(text):
    safe_text = escape_md_v2(text)
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payloads = [
        {"chat_id": CHAT_ID, "text": safe_text, "parse_mode": "MarkdownV2"},
        {"chat_id": TELEGRAM_CHANNEL_ID, "text": safe_text, "parse_mode": "MarkdownV2"}
    ]
    for payload in payloads:
        try:
            r = requests.post(url, json=payload, timeout=10)
            if r.status_code != 200:
                logger.warning("Telegram send failed %s -> %s", r.status_code, r.text)
        except requests.exceptions.Timeout:
            logger.warning("❗ Timeout occurred while trying to send message to Telegram.")
        except requests.exceptions.RequestException as e:
            logger.warning(f"❗ An error occurred while sending Telegram: {e}")

def format_alert(pair, action, confidence, reasons, trend, extras=None):
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    reasons_text = " + ".join(reasons) if reasons else "None"
    extras_text = ""
    if extras:
        extras_text = "\nConforms: " + ", ".join(str(x) for x in extras)
    msg = (
        f"✅ *{action}* — {pair.replace('=X','').replace('-USD','')}\n"
        f"📊 Trend: {trend}\n"
        f"🎯 Confidence: {confidence}%\n"
        f"🧾 Reasons: {reasons_text}{extras_text}\n"
        f"🕐 Time: {now}"
    )
    return msg

# ================ SMC DETECTION ================
def detect_ema_trend(df):
    if df is None or len(df) < 10:
        return 'SIDE', {}
    close = df['Close']
    ema50 = safe_float(get_ema(close, 50).iloc[-1]) if len(close) >= 50 else None
    ema200 = None
    if len(close) >= 200:
        ema200 = safe_float(get_ema(close, 200).iloc[-1])
    last_close = safe_float(close.iloc[-1])
    if ema200 is not None and ema50 is not None and last_close is not None:
        if last_close > ema50 and ema50 > ema200:
            return 'UP', {'ema50': ema50, 'ema200': ema200}
        if last_close < ema50 and ema50 < ema200:
            return 'DOWN', {'ema50': ema50, 'ema200': ema200}
    if ema50 is not None and last_close is not None:
        if last_close > ema50:
            return 'UP', {'ema50': ema50}
        if last_close < ema50:
            return 'DOWN', {'ema50': ema50}
    return 'SIDE', {'ema50': ema50, 'ema200': ema200}

def detect_swing_bos(df):
    if df is None or len(df) < 6:
        return None
    last_close = safe_float(df['Close'].iloc[-1])
    recent_high = safe_float(df['High'].iloc[-6:-1].max())
    recent_low = safe_float(df['Low'].iloc[-6:-1].min())
    if last_close is None:
        return None
    if recent_high is not None and last_close > recent_high:
        return 'BoS_UP'
    if recent_low is not None and last_close < recent_low:
        return 'BoS_DOWN'
    return None

def detect_order_block(df):
    if df is None or len(df) < 6:
        return None
    recent = df.iloc[-6:-1].copy()
    recent['body'] = (recent['Close'] - recent['Open']).abs()
    avg_body = recent['body'].mean()
    if np.isnan(avg_body):
        return None
    for i in range(len(recent)-1):
        r0 = recent.iloc[i]
        r1 = recent.iloc[i+1]
        r0_close = safe_float(r0['Close'])
        r0_open = safe_float(r0['Open'])
        r1_close = safe_float(r1['Close'])
        r1_open = safe_float(r1['Open'])
        r0_body = safe_float(r0['body'])
        if None in (r0_close, r0_open, r1_close, r1_open, r0_body):
            continue
        if (r0_close < r0_open) and (r0_body >= max(1e-9, avg_body * 1.0)) and (r1_close > r1_open):
            return 'Bullish OB'
        if (r0_close > r0_open) and (r0_body >= max(1e-9, avg_body * 1.0)) and (r1_close < r1_open):
            return 'Bearish OB'
    return None

def detect_liquidity_grab(df):
    if df is None or len(df) < 6:
        return None
    last = df.iloc[-1]
    prev_high = safe_float(df['High'].iloc[-6:-1].max())
    prev_low = safe_float(df['Low'].iloc[-6:-1].min())
    last_high = safe_float(last['High'])
    last_low = safe_float(last['Low'])
    last_close = safe_float(last['Close'])
    if None in (prev_high, prev_low, last_close):
        return None
    if last_high is not None and last_high > prev_high and last_close < prev_high:
        return 'Liquidity Grab High'
    if last_low is not None and last_low < prev_low and last_close > prev_low:
        return 'Liquidity Grab Low'
    return None

def build_pair_dfs(df):
    dfs = {}
    for pair in df['Ticker'].unique():
        dfs[pair] = df[df['Ticker'] == pair].copy()
        dfs[pair].reset_index(drop=True, inplace=True)
    return dfs

def analyze_pair(pair, df):
    if df is None or len(df) < 30:
        return {'error': 'Not enough data'}
    if not is_market_open(pair):
        return {'error': 'Market closed'}

    trend, extras = detect_ema_trend(df)
    bos = detect_swing_bos(df)
    ob = detect_order_block(df)
    lg = detect_liquidity_grab(df)

    reasons = []
    confidence = 0
    action = None

    if trend == 'UP':
        confidence += 30
    elif trend == 'DOWN':
        confidence += 30
    else:
        confidence += 10

    if bos == 'BoS_UP':
        confidence += 25
        reasons.append("Break of Structure Up")
    elif bos == 'BoS_DOWN':
        confidence += 25
        reasons.append("Break of Structure Down")

    if ob == 'Bullish OB':
        confidence += 20
        reasons.append("Bullish Order Block")
    elif ob == 'Bearish OB':
        confidence += 20
        reasons.append("Bearish Order Block")

    if lg:
        confidence += 10
        reasons.append("Liquidity Grab")

    if confidence >= CONFIDENCE_THRESHOLD:
        if bos == 'BoS_UP' or ob == 'Bullish OB':
            action = 'BUY'
        elif bos == 'BoS_DOWN' or ob == 'Bearish OB':
            action = 'SELL'

    return {
        'action': action,
        'confidence': confidence,
        'reasons': reasons,
        'trend': trend,
        'extras': list(extras.values())
    }

def main():
    pairs = CRYPTO_PAIRS + FOREX_PAIRS + COMMODITIES
    while True:
        logger.info("Starting data fetch cycle...")
        try:
            yf_tickers = yf.Tickers(" ".join(pairs))
            data_all = yf_tickers.history(period=YF_PERIOD, interval='1m', actions=False)
        except Exception as e:
            logger.error(f"Failed to download data: {e}")
            time.sleep(SCAN_INTERVAL_SECONDS)
            continue

        if data_all.empty:
            logger.warning("No data fetched from yfinance.")
            time.sleep(SCAN_INTERVAL_SECONDS)
            continue

        if isinstance(data_all.columns, pd.MultiIndex):
            df_long = pd.DataFrame()
            for pair in pairs:
                if ('Close', pair) in data_all.columns:
                    temp = pd.DataFrame({
                        'Open': data_all[('Open', pair)],
                        'High': data_all[('High', pair)],
                        'Low': data_all[('Low', pair)],
                        'Close': data_all[('Close', pair)],
                        'Volume': data_all[('Volume', pair)],
                    })
                    temp['Ticker'] = pair
                    df_long = pd.concat([df_long, temp])
            df_long.reset_index(inplace=True)
        else:
            logger.error("Unexpected data format from yfinance.")
            time.sleep(SCAN_INTERVAL_SECONDS)
            continue

        pair_dfs = build_pair_dfs(df_long)

        for pair, df1 in pair_dfs.items():
            logger.info(f"Analyzing {pair} with {len(df1)} rows.")
            analysis = analyze_pair(pair, df1)
            if 'error' in analysis:
                logger.info(f"Skipping {pair}: {analysis['error']}")
                continue

            confidence = analysis['confidence']
            action = analysis['action']
            reasons = analysis['reasons']
            trend = analysis['trend']
            extras = analysis['extras']

            logger.info(f"{pair}: Confidence={confidence}, Action={action}, Reasons={reasons}, Trend={trend}")

            last_signal = LAST_SIGNALS.get(pair, {}).get('action')
            last_confidence = LAST_SIGNALS.get(pair, {}).get('confidence', 0)

            if action and confidence >= CONFIDENCE_THRESHOLD:
                if last_signal != action or confidence > last_confidence:
                    alert_msg = format_alert(pair, action, confidence, reasons, trend, extras)
                    send_telegram(alert_msg)
                    LAST_SIGNALS[pair] = {'action': action, 'confidence': confidence, 'time': datetime.utcnow()}
                    logger.info(f"Alert sent for {pair}: {action} with confidence {confidence}%")
                else:
                    logger.info(f"No new signal for {pair} (last signal: {last_signal} at {last_confidence}%)")
            else:
                logger.info(f"No strong signal for {pair} (confidence: {confidence}%)")

        logger.info(f"Sleeping for {SCAN_INTERVAL_SECONDS} seconds before next scan...")
        time.sleep(SCAN_INTERVAL_SECONDS)

if __name__ == "__main__":
    main()
