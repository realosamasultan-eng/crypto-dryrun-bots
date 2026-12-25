# Cloud Dry-Run Bots

Free paper-trading runner for three Binance spot strategies on 4-hour candles.

**Paper trading only.** This repository never uses exchange API keys and never places real orders. It reads public candles from `https://data-api.binance.vision`.

| Bot | Strategy | Pairs | Stake | Max open | Wallet |
| --- | --- | --- | --- | --- | --- |
| 1 | TrendBreakout | BTC, ETH, SOL, NEAR, TAO / USDT | 100 USDT | 3 | 1000 USDT |
| 2 | TrendBreakoutBTC (`BTC_MODE=basic`, `BTC_EXIT=1`) | top 100 USDT pairs | 90 USDT | 10 | 1000 USDT |
| 3 | VolatilitySqueezeBreakout | BTC, ETH, SOL, BNB / USDT | 100 USDT | 3 | 1000 USDT |

GitHub Actions runs the bots 5 minutes after each 4h candle closes, saves `data/state.json`, and refreshes the dashboard in `docs/`.

## Setup (about 3 steps)

1. **Create the repository**
   - On GitHub, create a new repository (private is fine; scheduled runs use a small part of the free 2,000 minutes/month).
   - Upload the contents of this folder, including `.github/workflows/run-bots.yml`.

2. **Allow the workflow to save results**
   - Open **Settings → Actions → General → Workflow permissions**.
   - Select **Read and write permissions**, then save.

3. **Turn on the dashboard and run once**
   - Open **Settings → Pages**.
   - Source: **Deploy from a branch**. Branch: **main**. Folder: **/docs**. Save.
   - Open **Actions → Run dry-run bots → Run workflow**.
   - After it finishes, the dashboard is at `https://<your-username>.github.io/<repo-name>/`.

The schedule then continues on its own. You can press **Run workflow** anytime. If the latest closed 4h candle was already processed, a second run does not change trades.

Optional: add a repository secret named `DISCORD_WEBHOOK_URL` if you want entry/exit alerts. It is not required.

## What is stored

- `data/state.json` — wallets, open trades, closed trades, equity curve, last processed closed candle per bot.
- `docs/index.html` and `docs/data.json` — static dashboard (GitHub Pages, no build step).

Fees are 0.10% per side, matching Binance spot. Fills for a signal on a closed candle use the open of the next candle.
