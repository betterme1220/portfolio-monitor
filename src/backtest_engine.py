"""
回测引擎
- 用 vectorbt 对场内品种做布林线+量价策略回测
- 策略：布林下轨+缩量买入，布林上轨+放量卖出，每次调1/4仓
- 输出：胜率、年化收益、最大回撤、夏普比率
"""
import pandas as pd
import numpy as np
import vectorbt as vbt
import baostock as bs
import logging
import time
from pathlib import Path
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def _fetch_backtest_data(code: str, years: int = 3) -> pd.DataFrame:
    """
    拉取回测用的长周期历史数据（含成交量/换手率）
    返回 DataFrame[date, open, high, low, close, volume, turnover_rate]
    """
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=years * 365 + 30)).strftime('%Y-%m-%d')

    if code.startswith('6') or code.startswith('5'):
        bs_code = f"sh.{code}"
    else:
        bs_code = f"sz.{code}"

    try:
        rs = bs.query_history_k_data_plus(
            bs_code,
            "date,open,high,low,close,volume,turn",
            start_date=start_date,
            end_date=end_date,
            frequency="d",
            adjustflag="2"
        )

        if rs.error_code != '0':
            logger.debug(f"  {code} 回测数据拉取失败: {rs.error_msg}")
            return pd.DataFrame()

        df = rs.get_data()
        if df.empty:
            return pd.DataFrame()

        df['date'] = pd.to_datetime(df['date'])
        for col in ['open', 'high', 'low', 'close', 'volume', 'turn']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        df = df.rename(columns={'turn': 'turnover_rate'})
        df = df.dropna(subset=['close'])
        df = df[df['close'] > 0]
        df = df.set_index('date').sort_index()

        return df

    except Exception as e:
        logger.debug(f"  {code} 回测数据异常: {e}")
        return pd.DataFrame()


def _generate_signals(df: pd.DataFrame, boll_window: int = 20, boll_std: float = 2.0,
                      shrink_ratio: float = 0.7, expand_ratio: float = 1.5) -> tuple:
    """
    生成买卖信号序列
    买入条件：收盘价 <= 布林下轨 且 换手率 < 20日均换手 × shrink_ratio
    卖出条件：收盘价 >= 布林上轨 且 换手率 > 20日均换手 × expand_ratio
    返回 (entries: Series[bool], exits: Series[bool])
    """
    close = df['close']
    turnover = df['turnover_rate']

    # 布林线
    ma = close.rolling(window=boll_window).mean()
    std = close.rolling(window=boll_window).std()
    upper = ma + boll_std * std
    lower = ma - boll_std * std

    # 换手率均值
    turn_ma = turnover.rolling(window=boll_window).mean()

    # 买入信号：触及下轨 + 缩量
    entries = (close <= lower) & (turnover < turn_ma * shrink_ratio)

    # 卖出信号：触及上轨 + 放量
    exits = (close >= upper) & (turnover > turn_ma * expand_ratio)

    # 填充NaN为False
    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits


def _run_single_backtest(code: str, df: pd.DataFrame, config: dict) -> dict:
    """
    对单只品种运行回测
    返回结果字典
    """
    boll_config = config.get('bollinger', {})
    vol_config = config.get('volume', {})
    pos_config = config.get('position', {})
    initial_cash = config.get('initial_cash', 100000)

    boll_window = boll_config.get('window', 20)
    boll_std = boll_config.get('std_dev', 2.0)
    shrink_ratio = vol_config.get('shrink_ratio', 0.7)
    expand_ratio = vol_config.get('expand_ratio', 1.5)
    adjust_ratio = pos_config.get('adjust_ratio', 0.25)

    entries, exits = _generate_signals(df, boll_window, boll_std, shrink_ratio, expand_ratio)

    # 如果信号太少，跳过
    if entries.sum() < 3 or exits.sum() < 3:
        return None

    try:
        # vectorbt 回测
        pf = vbt.Portfolio.from_signals(
            close=df['close'],
            entries=entries,
            exits=exits,
            init_cash=initial_cash,
            size=adjust_ratio,
            size_type='percent',
            fees=0.001,
            slippage=0.001,
            freq='1D'
        )

        total_return = pf.total_return()
        n_days = len(df)
        annual_return = (1 + total_return) ** (252 / max(n_days, 1)) - 1
        max_dd = pf.max_drawdown()
        sharpe = pf.sharpe_ratio()

        trades = pf.trades.records_readable
        if len(trades) > 0:
            win_trades = len(trades[trades['PnL'] > 0])
            total_trades = len(trades)
            win_rate = win_trades / total_trades
        else:
            win_rate = 0
            total_trades = 0

        entry_count = int(entries.sum())
        exit_count = int(exits.sum())

        return {
            '代码': code,
            '回测天数': n_days,
            '交易次数': total_trades,
            '胜率': round(win_rate, 4),
            '总收益率': round(float(total_return), 4),
            '年化收益率': round(float(annual_return), 4),
            '最大回撤': round(float(max_dd), 4),
            '夏普比率': round(float(sharpe), 4) if not np.isnan(sharpe) else 0,
            '买入信号数': entry_count,
            '卖出信号数': exit_count,
        }

    except Exception as e:
        logger.warning(f"  {code} 回测计算失败: {e}")
        return None


def run_backtest(portfolio_df, columns: dict, cash_codes: list, config: dict) -> str:
    """
    主入口：对所有场内品种运行回测
    返回报告文件路径
    """
    backtest_config = config.get('backtest', {})
    if not backtest_config.get('enabled', False):
        logger.info("[回测] 未启用")
        return ""

    years = backtest_config.get('years', 3)
    output_file = backtest_config.get('output_file', 'output/回测报告.xlsx')
    class_weights = backtest_config.get('class_weights', {})

    code_col = columns['code']
    name_col = columns['name']
    type_col = columns['type']
    channel_col = columns['channel']

    # 筛选场内品种
    codes_info = []
    for _, row in portfolio_df.iterrows():
        code = str(row[code_col]).strip()
        if not code or code == 'nan' or code in cash_codes:
            continue
        if len(code) != 6 or not code.isdigit():
            continue
        channel = str(row.get(channel_col, '')).strip()
        if channel != '场内':
            continue
        codes_info.append({
            'code': code,
            'name': row.get(name_col, ''),
            'type': row.get(type_col, ''),
        })

    # 去重
    seen = set()
    unique_codes = []
    for info in codes_info:
        if info['code'] not in seen:
            seen.add(info['code'])
            unique_codes.append(info)

    logger.info(f"[回测] 开始，{len(unique_codes)} 只场内品种，回测 {years} 年")

    # 登录 baostock
    lg = bs.login()
    if lg.error_code != '0':
        logger.error(f"[回测] baostock登录失败: {lg.error_msg}")
        return ""

    results = []
    for i, info in enumerate(unique_codes):
        code = info['code']
        df = _fetch_backtest_data(code, years)

        if df.empty or len(df) < 120:
            logger.debug(f"  {code} 数据不足，跳过")
            continue

        result = _run_single_backtest(code, df, backtest_config)
        if result:
            result['名称'] = info['name']
            result['类型'] = info['type']
            results.append(result)

        if (i + 1) % 10 == 0:
            logger.info(f"  回测进度: {i+1}/{len(unique_codes)}")

        time.sleep(0.5)

    bs.logout()

    if not results:
        logger.warning("[回测] 无有效结果")
        return ""

    # 生成报告
    result_df = pd.DataFrame(results)

    # 计算目标权重
    result_df['资产类权重'] = result_df['类型'].map(class_weights).fillna(0)
    type_counts = result_df.groupby('类型')['代码'].count()
    result_df['类内数量'] = result_df['类型'].map(type_counts)
    result_df['目标权重'] = result_df['资产类权重'] / result_df['类内数量']
    result_df['目标权重'] = result_df['目标权重'].round(4)

    # 排序
    col_order = ['代码', '名称', '类型', '目标权重', '回测天数', '交易次数',
                 '胜率', '总收益率', '年化收益率', '最大回撤', '夏普比率',
                 '买入信号数', '卖出信号数']
    col_order = [c for c in col_order if c in result_df.columns]
    result_df = result_df[col_order].sort_values('年化收益率', ascending=False)

    # 写入Excel
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(str(output_path), engine='xlsxwriter') as writer:
        result_df.to_excel(writer, sheet_name='回测结果', index=False)

        # 汇总Sheet
        summary_data = {
            '指标': ['品种数', '平均胜率', '平均年化收益', '平均最大回撤',
                     '平均夏普比率', '胜率>50%品种数', '年化>10%品种数'],
            '值': [
                len(result_df),
                f"{result_df['胜率'].mean():.1%}",
                f"{result_df['年化收益率'].mean():.1%}",
                f"{result_df['最大回撤'].mean():.1%}",
                f"{result_df['夏普比率'].mean():.2f}",
                len(result_df[result_df['胜率'] > 0.5]),
                len(result_df[result_df['年化收益率'] > 0.1]),
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='汇总', index=False)

        # 按类型汇总
        type_summary = result_df.groupby('类型').agg({
            '代码': 'count',
            '胜率': 'mean',
            '年化收益率': 'mean',
            '最大回撤': 'mean',
            '夏普比率': 'mean',
        }).rename(columns={'代码': '品种数'}).round(4)
        type_summary.to_excel(writer, sheet_name='按类型汇总')

    logger.info(f"[回测] 完成，报告: {output_path}")
    logger.info(f"[回测] 平均胜率 {result_df['胜率'].mean():.1%}，"
                f"平均年化 {result_df['年化收益率'].mean():.1%}，"
                f"平均最大回撤 {result_df['最大回撤'].mean():.1%}")

    return str(output_path)