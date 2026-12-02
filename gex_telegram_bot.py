import os
import asyncio
import yfinance as yf
import numpy as np
from scipy.stats import norm
from datetime import datetime
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

# ────────────────────────────
# ⚡ CONFIG — PUT YOUR TOKEN HERE
# ────────────────────────────
BOT_TOKEN = os.getenv("BOT_TOKEN")

# ────────────────────────────
# 📐 GEX CALCULATIONS
# ────────────────────────────
def black_scholes_gamma(S, K, r, sigma, T):
    T = max(T, 0.0001)
    sigma = max(sigma, 0.01)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))

def get_current_price(stock):
    try:
        hist = stock.history(period='2d')
        if len(hist) >= 1:
            return hist['Close'].iloc[-1]
    except:
        pass
    for key in ['regularMarketPrice', 'currentPrice', 'previousClose']:
        if stock.info.get(key):
            return stock.info[key]
    return None

def get_gex_levels(ticker):
    stock = yf.Ticker(ticker)
    expirations = stock.options
    if not expirations:
        return None, None, "❌ No option data for this ticker."
    
    nearest_exp = expirations[0]
    S = get_current_price(stock)
    if not S:
        return None, None, "❌ Could not fetch price."
    
    try:
        expiry_date = datetime.strptime(nearest_exp, '%Y-%m-%d')
        days_to_exp = max((expiry_date - datetime.now()).days, 1)
        T = days_to_exp / 365.0
        r = 0.05
        
        chain = stock.option_chain(nearest_exp)
        calls, puts = chain.calls, chain.puts
        all_strikes = sorted(set(list(calls['strike']) + list(puts['strike'])))
        
        gex_data = {}
        for K in all_strikes:
            c = calls[calls['strike'] == K]
            p = puts[puts['strike'] == K]
            call_oi = c['openInterest'].sum() if not c.empty else 0
            put_oi = p['openInterest'].sum() if not p.empty else 0
            call_iv = c['impliedVolatility'].mean() if not c.empty and c['impliedVolatility'].sum() > 0 else 0.3
            put_iv = p['impliedVolatility'].mean() if not p.empty and p['impliedVolatility'].sum() > 0 else 0.3
            
            gex_call = black_scholes_gamma(S, K, r, call_iv, T) * call_oi * 100 * (S ** 2)
            gex_put = -black_scholes_gamma(S, K, r, put_iv, T) * put_oi * 100 * (S ** 2)
            gex_data[K] = gex_call + gex_put
        
        # Gamma Flip
        cumulative = np.cumsum([gex_data[k] for k in all_strikes])
        flip_pos = np.where(np.diff(np.sign(cumulative)))[0]
        if len(flip_pos) > 0:
            i = flip_pos[0]
            x1, y1 = all_strikes[i], cumulative[i]
            x2, y2 = all_strikes[i+1], cumulative[i+1]
            gamma_flip = x1 + (0 - y1) * (x2 - x1) / (y2 - y1)
        else:
            gamma_flip = all_strikes[np.argmin(np.abs(cumulative))]
        
        above = [(k, v) for k, v in gex_data.items() if k >= S]
        below = [(k, v) for k, v in gex_data.items() if k <= S]
        
        call_wall = max(above, key=lambda x: abs(x[1]))[0] if above else None
        put_wall = min(below, key=lambda x: abs(x[1]))[0] if below else None
        max_gamma = max(gex_data.items(), key=lambda x: abs(x[1]))[0]
        
        idx = np.searchsorted(all_strikes, S)
        near_support = all_strikes[max(0, idx-1)] if idx > 0 else put_wall
        near_resist = all_strikes[min(len(all_strikes)-1, idx+1)] if idx < len(all_strikes)-1 else call_wall
        
        support_zones = sorted(below, key=lambda x: abs(x[1]), reverse=True)[:4]
        resist_zones = sorted(above, key=lambda x: abs(x[1]), reverse=True)[:4]
        
        levels = {
            'price': S,
            'gamma_flip': round(gamma_flip, 2),
            'put_wall': put_wall,
            'call_wall': call_wall,
            'max_gamma': max_gamma,
            'near_support': near_support,
            'near_resist': near_resist,
            'support_zones': [k for k, _ in support_zones],
            'resist_zones': [k for k, _ in resist_zones],
        }
        return levels, nearest_exp, None
    
    except Exception as e:
        return None, None, f"❌ Error: {str(e)}"

# ────────────────────────────
# 🤖 TELEGRAM BOT HANDLERS
# ────────────────────────────
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = """📊 *GEX Support & Resistance Bot*

Send me any ticker like:
`INTC`
`AAPL`
`SPY`
`NVDA`

I'll reply with the GEX card instantly!

Commands:
/help — Show help
/about — Info & disclaimer
"""
    await update.message.reply_text(text, parse_mode='Markdown')

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = """ℹ️ *How to use:*

Just send a ticker symbol — example:
`AAPL` → Apple GEX levels
`SPY` → S&P 500 ETF
`MSFT` → Microsoft

What the numbers mean:
⚖️ *Flip Line* — Above = bullish bias, Below = bearish bias
🟢 *Support Wall* — Strong put support below price
🔴 *Resistance Wall* — Strong call resistance above price
🔥 *Zones* — Heaviest GEX concentrations

⚠️ *For educational purposes only — NOT financial advice*
Data: Yahoo Finance (delayed)
"""
    await update.message.reply_text(text, parse_mode='Markdown')

async def about_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = """📈 *GEX Bot — About*

Calculates Gamma Exposure (GEX) from nearest expiration options chain.

*Not financial advice* — this tool shows dealer hedging pressure, not buy/sell signals.
Always do your own research!

Built with ❤️ using Python & Yahoo Finance data
"""
    await update.message.reply_text(text, parse_mode='Markdown')

async def handle_ticker(update: Update, context: ContextTypes.DEFAULT_TYPE):
    ticker = update.message.text.strip().upper()
    
    status_msg = await update.message.reply_text(f"🔄 Fetching {ticker}...")
    
    levels, expiry, error = get_gex_levels(ticker)
    
    if error:
        await status_msg.edit_text(error)
        return
    
    # Build the response message
    if levels['price'] < levels['gamma_flip']:
        regime = "🔸 *BELOW Flip Line* → Moves tend to accelerate; supports key"
    else:
        regime = "🔹 *ABOVE Flip Line* → Smoother action; resistance caps moves"
    
    msg = f"""📊 *{ticker} — GEX Card*
📅 Expiry: {expiry}

💰 *Current Price:* {levels['price']:.2f}
⚖️ *Gamma Flip:*   {levels['gamma_flip']:.2f}

🟢 *STRONG SUPPORT*
Wall:      {levels['put_wall']:.2f}
Near:      {levels['near_support']:.2f}
Zones:     {' / '.join(f'{x:.2f}' for x in levels['support_zones'])}

🔴 *STRONG RESISTANCE*
Wall:      {levels['call_wall']:.2f}
Near:      {levels['near_resist']:.2f}
Zones:     {' / '.join(f'{x:.2f}' for x in levels['resist_zones'])}

🧱 *Max Gamma Wall:* {levels['max_gamma']:.2f}

{regime}

⚠️ *NOT financial advice — for educational use only*
"""
    
    await status_msg.edit_text(msg, parse_mode='Markdown')

def main():
    print("🤖 Starting GEX Telegram Bot...")
    print(f"Token configured: {'✅' if BOT_TOKEN != 'YOUR_BOT_TOKEN_HERE' else '❌ PLEASE SET YOUR TOKEN FIRST'}")
    
    application = ApplicationBuilder().token(BOT_TOKEN).build()
    
    # Register handlers
    application.add_handler(CommandHandler('start', start))
    application.add_handler(CommandHandler('help', help_cmd))
    application.add_handler(CommandHandler('about', about_cmd))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_ticker))
    
    print("✅ Bot running! Open Telegram and send a message to your bot.")
    application.run_polling()

if __name__ == "__main__":
    main()
import os
import asyncio
import yfinance as yf
import numpy as np
from scipy.stats import norm
from datetime import datetime
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

# ────────────────────────────
# ⚡ CONFIG — PUT YOUR TOKEN HERE
# ────────────────────────────
BOT_TOKEN = "YOUR_BOT_TOKEN_HERE"  # ← Replace with your token

# ────────────────────────────
# 📐 GEX CALCULATIONS
# ────────────────────────────
def black_scholes_gamma(S, K, r, sigma, T):
    T = max(T, 0.0001)
    sigma = max(sigma, 0.01)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))

def get_current_price(stock):
    try:
        hist = stock.history(period='2d')
        if len(hist) >= 1:
            return hist['Close'].iloc[-1]
    except:
        pass
    for key in ['regularMarketPrice', 'currentPrice', 'previousClose']:
        if stock.info.get(key):
            return stock.info[key]
    return None

def get_gex_levels(ticker):
    stock = yf.Ticker(ticker)
    expirations = stock.options
    if not expirations:
        return None, None, "❌ No option data for this ticker."
    
    nearest_exp = expirations[0]
    S = get_current_price(stock)
    if not S:
        return None, None, "❌ Could not fetch price."
    
    try:
        expiry_date = datetime.strptime(nearest_exp, '%Y-%m-%d')
        days_to_exp = max((expiry_date - datetime.now()).days, 1)
        T = days_to_exp / 365.0
        r = 0.05
        
        chain = stock.option_chain(nearest_exp)
        calls, puts = chain.calls, chain.puts
        all_strikes = sorted(set(list(calls['strike']) + list(puts['strike'])))
        
        gex_data = {}
        for K in all_strikes:
            c = calls[calls['strike'] == K]
            p = puts[puts['strike'] == K]
            call_oi = c['openInterest'].sum() if not c.empty else 0
            put_oi = p['openInterest'].sum() if not p.empty else 0
            call_iv = c['impliedVolatility'].mean() if not c.empty and c['impliedVolatility'].sum() > 0 else 0.3
            put_iv = p['impliedVolatility'].mean() if not p.empty and p['impliedVolatility'].sum() > 0 else 0.3
            
            gex_call = black_scholes_gamma(S, K, r, call_iv, T) * call_oi * 100 * (S ** 2)
            gex_put = -black_scholes_gamma(S, K, r, put_iv, T) * put_oi * 100 * (S ** 2)
            gex_data[K] = gex_call + gex_put
        
        # Gamma Flip
        cumulative = np.cumsum([gex_data[k] for k in all_strikes])
        flip_pos = np.where(np.diff(np.sign(cumulative)))[0]
        if len(flip_pos) > 0:
            i = flip_pos[0]
            x1, y1 = all_strikes[i], cumulative[i]
            x2, y2 = all_strikes[i+1], cumulative[i+1]
            gamma_flip = x1 + (0 - y1) * (x2 - x1) / (y2 - y1)
        else:
            gamma_flip = all_strikes[np.argmin(np.abs(cumulative))]
        
        above = [(k, v) for k, v in gex_data.items() if k >= S]
        below = [(k, v) for k, v in gex_data.items() if k <= S]
        
        call_wall = max(above, key=lambda x: abs(x[1]))[0] if above else None
        put_wall = min(below, key=lambda x: abs(x[1]))[0] if below else None
        max_gamma = max(gex_data.items(), key=lambda x: abs(x[1]))[0]
        
        idx = np.searchsorted(all_strikes, S)
        near_support = all_strikes[max(0, idx-1)] if idx > 0 else put_wall
        near_resist = all_strikes[min(len(all_strikes)-1, idx+1)] if idx < len(all_strikes)-1 else call_wall
        
        support_zones = sorted(below, key=lambda x: abs(x[1]), reverse=True)[:4]
        resist_zones = sorted(above, key=lambda x: abs(x[1]), reverse=True)[:4]
        
        levels = {
            'price': S,
            'gamma_flip': round(gamma_flip, 2),
            'put_wall': put_wall,
            'call_wall': call_wall,
            'max_gamma': max_gamma,
            'near_support': near_support,
            'near_resist': near_resist,
            'support_zones': [k for k, _ in support_zones],
            'resist_zones': [k for k, _ in resist_zones],
        }
        return levels, nearest_exp, None
    
    except Exception as e:
        return None, None, f"❌ Error: {str(e)}"

# ────────────────────────────
# 🤖 TELEGRAM BOT HANDLERS
# ────────────────────────────
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = """📊 *GEX Support & Resistance Bot*

Send me any ticker like:
`INTC`
`AAPL`
`SPY`
`NVDA`

I'll reply with the GEX card instantly!

Commands:
/help — Show help
/about — Info & disclaimer
"""
    await update.message.reply_text(text, parse_mode='Markdown')

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = """ℹ️ *How to use:*

Just send a ticker symbol — example:
`AAPL` → Apple GEX levels
`SPY` → S&P 500 ETF
`MSFT` → Microsoft

What the numbers mean:
⚖️ *Flip Line* — Above = bullish bias, Below = bearish bias
🟢 *Support Wall* — Strong put support below price
🔴 *Resistance Wall* — Strong call resistance above price
🔥 *Zones* — Heaviest GEX concentrations

⚠️ *For educational purposes only — NOT financial advice*
Data: Yahoo Finance (delayed)
"""
    await update.message.reply_text(text, parse_mode='Markdown')

async def about_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = """📈 *GEX Bot — About*

Calculates Gamma Exposure (GEX) from nearest expiration options chain.

*Not financial advice* — this tool shows dealer hedging pressure, not buy/sell signals.
Always do your own research!

Built with ❤️ using Python & Yahoo Finance data
"""
    await update.message.reply_text(text, parse_mode='Markdown')

async def handle_ticker(update: Update, context: ContextTypes.DEFAULT_TYPE):
    ticker = update.message.text.strip().upper()
    
    status_msg = await update.message.reply_text(f"🔄 Fetching {ticker}...")
    
    levels, expiry, error = get_gex_levels(ticker)
    
    if error:
        await status_msg.edit_text(error)
        return
    
    # Build the response message
    if levels['price'] < levels['gamma_flip']:
        regime = "🔸 *BELOW Flip Line* → Moves tend to accelerate; supports key"
    else:
        regime = "🔹 *ABOVE Flip Line* → Smoother action; resistance caps moves"
    
    msg = f"""📊 *{ticker} — GEX Card*
📅 Expiry: {expiry}

💰 *Current Price:* {levels['price']:.2f}
⚖️ *Gamma Flip:*   {levels['gamma_flip']:.2f}

🟢 *STRONG SUPPORT*
Wall:      {levels['put_wall']:.2f}
Near:      {levels['near_support']:.2f}
Zones:     {' / '.join(f'{x:.2f}' for x in levels['support_zones'])}

🔴 *STRONG RESISTANCE*
Wall:      {levels['call_wall']:.2f}
Near:      {levels['near_resist']:.2f}
Zones:     {' / '.join(f'{x:.2f}' for x in levels['resist_zones'])}

🧱 *Max Gamma Wall:* {levels['max_gamma']:.2f}

{regime}

⚠️ *NOT financial advice — for educational use only*
"""
    
    await status_msg.edit_text(msg, parse_mode='Markdown')

def main():
    print("🤖 Starting GEX Telegram Bot...")
    print(f"Token configured: {'✅' if BOT_TOKEN != 'YOUR_BOT_TOKEN_HERE' else '❌ PLEASE SET YOUR TOKEN FIRST'}")
    
    application = ApplicationBuilder().token(BOT_TOKEN).build()
    
    # Register handlers
    application.add_handler(CommandHandler('start', start))
    application.add_handler(CommandHandler('help', help_cmd))
    application.add_handler(CommandHandler('about', about_cmd))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_ticker))
    
    print("✅ Bot running! Open Telegram and send a message to your bot.")
    application.run_polling()

if __name__ == "__main__":
    main()
