import os
import talib.abstract as ta
from pandas import DataFrame
from freqtrade.strategy import IStrategy, merge_informative_pair

TF = os.environ.get("TF", "4h")
ENTRY_N = int(os.environ.get("ENTRY_N", "20"))
EXIT_N = int(os.environ.get("EXIT_N", "10"))
BTC_MODE = os.environ.get("BTC_MODE", "strong")   # off | basic | strong
BTC_EXIT = os.environ.get("BTC_EXIT", "0") == "1"  # sell everything when BTC breaks down


class TrendBreakoutBTC(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = TF
    can_short = False
    minimal_roi = {"0": 100}
    stoploss = -0.10
    startup_candle_count = 300
    process_only_new_candles = True

    def informative_pairs(self):
        return [("BTC/USDT", self.timeframe)]

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema200"] = ta.EMA(dataframe, timeperiod=200)
        dataframe["hi"] = dataframe["high"].rolling(ENTRY_N).max().shift(1)
        dataframe["lo"] = dataframe["low"].rolling(EXIT_N).min().shift(1)
        btc = self.dp.get_pair_dataframe("BTC/USDT", self.timeframe)
        b = btc[["date", "close"]].copy()
        b["ema50"] = ta.EMA(btc, timeperiod=50)
        b["ema200"] = ta.EMA(btc, timeperiod=200)
        b["lo"] = btc["low"].rolling(EXIT_N).min().shift(1)
        # BTC healthy: above its 200 average
        ok = b["close"] > b["ema200"]
        if BTC_MODE == "strong":
            # also: 50 above 200, and BTC has not broken its recent low
            ok = ok & (b["ema50"] > b["ema200"]) & (b["close"] > b["lo"])
        b["ok"] = ok.astype(int)
        b["down"] = (b["close"] < b["lo"]).astype(int)
        b = b[["date", "ok", "down"]]
        dataframe = merge_informative_pair(dataframe, b, self.timeframe, self.timeframe, ffill=True)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        cond = (dataframe["close"] > dataframe["hi"]) & (dataframe["close"] > dataframe["ema200"])
        if BTC_MODE != "off":
            cond = cond & (dataframe["ok_" + self.timeframe] == 1)
        dataframe.loc[cond, ["enter_long", "enter_tag"]] = (1, "breakout_btc_" + BTC_MODE)
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        cond = dataframe["close"] < dataframe["lo"]
        if BTC_EXIT:
            cond = cond | (dataframe["down_" + self.timeframe] == 1)
        dataframe.loc[cond, ["exit_long", "exit_tag"]] = (1, "exit")
        return dataframe
