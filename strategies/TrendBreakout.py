import os
from pandas import DataFrame
from freqtrade.strategy import IStrategy
import talib.abstract as ta


class TrendBreakout(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = os.environ.get("TF", "4h")
    can_short = False
    startup_candle_count = 250

    # No profit cap: winners run until the exit signal fires
    minimal_roi = {"0": 100}
    stoploss = -0.10
    use_exit_signal = True
    exit_profit_only = False

    ENTRY_N = int(os.environ.get("ENTRY_N", "20"))
    EXIT_N = int(os.environ.get("EXIT_N", "10"))

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema200"] = ta.EMA(dataframe, timeperiod=200)
        # highest high / lowest low of the previous candles (shifted so we never peek ahead)
        dataframe["don_high"] = dataframe["high"].rolling(self.ENTRY_N).max().shift(1)
        dataframe["don_low"] = dataframe["low"].rolling(self.EXIT_N).min().shift(1)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe["close"] > dataframe["don_high"])
            & (dataframe["close"] > dataframe["ema200"])
            & (dataframe["volume"] > 0),
            "enter_long",
        ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[(dataframe["close"] < dataframe["don_low"]), "exit_long"] = 1
        return dataframe