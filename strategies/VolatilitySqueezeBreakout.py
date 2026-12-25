"""
VolatilitySqueezeBreakout - long-only spot strategy for Freqtrade (INTERFACE_VERSION 3).

Inspired by the Bollinger/Keltner "squeeze" momentum-breakout rules widely shared by
systematic traders (e.g. the public 4h BTC squeeze rules posted by Trado_Trade on
TradingView: BB(20,2) inside KC(20,1.5) = squeeze; long when a squeeze happened in one of
the prior 6 candles, the candle closes above the upper Bollinger Band and above EMA200;
exit on a close back below the 20-candle average; stop about 2 x ATR).

Rules (closed candles only - no lookahead):
1. SQUEEZE: Bollinger Bands (20, 2.0) are fully inside the Keltner Channel
   (EMA20 +/- 1.5 x ATR20).
2. ARMED: a squeeze occurred on at least one of the previous 6 candles.
3. LONG: armed, close > upper Bollinger Band, close > EMA200, ADX(14) > 20 and rising,
   volume > 1.2 x its 20-candle average.
4. STOP: 2 x ATR(14) below the entry price (custom stoploss), capped by the hard stoploss.
5. EXIT: close back below SMA20, or the stop.

Dry-run / backtesting only. Past results do not guarantee future results.
"""

from datetime import datetime

import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import IStrategy, stoploss_from_absolute


class VolatilitySqueezeBreakout(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "1h"
    can_short = False

    minimal_roi = {"0": 100}  # exits are handled by the SMA20 exit and the ATR stop
    stoploss = -0.08
    use_custom_stoploss = True

    trailing_stop = False
    process_only_new_candles = True
    use_exit_signal = True
    startup_candle_count = 220

    BB_PERIOD = 20
    BB_STD = 2.0
    KC_MULT = 1.5
    SQUEEZE_LOOKBACK = 6
    ADX_MIN = 20
    VOL_MULT = 1.2
    ATR_STOP_MULT = 2.0

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = dataframe
        mid = df["close"].rolling(self.BB_PERIOD).mean()
        std = df["close"].rolling(self.BB_PERIOD).std(ddof=0)
        df["bb_mid"] = mid
        df["bb_upper"] = mid + self.BB_STD * std
        df["bb_lower"] = mid - self.BB_STD * std

        df["kc_mid"] = ta.EMA(df, timeperiod=self.BB_PERIOD)
        atr20 = ta.ATR(df, timeperiod=self.BB_PERIOD)
        df["kc_upper"] = df["kc_mid"] + self.KC_MULT * atr20
        df["kc_lower"] = df["kc_mid"] - self.KC_MULT * atr20

        squeeze = (df["bb_upper"] < df["kc_upper"]) & (df["bb_lower"] > df["kc_lower"])
        df["squeeze"] = squeeze.astype(int)
        # Squeeze seen in one of the previous SQUEEZE_LOOKBACK candles (not the current one).
        df["armed"] = df["squeeze"].shift(1).rolling(self.SQUEEZE_LOOKBACK).max().fillna(0)

        df["ema200"] = ta.EMA(df, timeperiod=200)
        df["adx"] = ta.ADX(df, timeperiod=14)
        df["atr"] = ta.ATR(df, timeperiod=14)
        df["vol_mean"] = df["volume"].shift(1).rolling(20).mean()
        return df

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        cond = (
            (dataframe["armed"] >= 1)
            & (dataframe["close"] > dataframe["bb_upper"])
            & (dataframe["close"] > dataframe["ema200"])
            & (dataframe["adx"] > self.ADX_MIN)
            & (dataframe["adx"] > dataframe["adx"].shift(1))
            & (dataframe["volume"] > dataframe["vol_mean"] * self.VOL_MULT)
        )
        dataframe.loc[cond, ["enter_long", "enter_tag"]] = (1, "squeeze_breakout")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe["close"] < dataframe["bb_mid"]) & (dataframe["volume"] > 0),
            ["exit_long", "exit_tag"],
        ] = (1, "close_below_sma20")
        return dataframe

    def custom_stoploss(self, pair, trade, current_time: datetime, current_rate,
                        current_profit, after_fill, **kwargs):
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        df = df[df["date"] < trade.open_date_utc]
        if df.empty:
            return None
        atr = float(df["atr"].iloc[-1])
        if atr != atr or atr <= 0:
            return None
        stop_price = trade.open_rate - self.ATR_STOP_MULT * atr
        return stoploss_from_absolute(stop_price, current_rate, is_short=False)
