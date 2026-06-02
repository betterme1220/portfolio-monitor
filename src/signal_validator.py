"""
信号验证模块
- 读取 signal_history.csv 中的历史信号
- 对每个信号，查看发出后 5/10/20 天的实际涨跌
- 统计信号准确率
- 输出验证报告
"""
import pandas as pd
import numpy as np
import baostock as bs
import logging
import time
from pathlib import Path
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def _get_price_after_n_days(code: str, signal_date: str, n_days: int) -> float:
    """
    获取信号日期后第N个交易日的收盘价
    返回收盘价，失败返回 None
    """
    if code.startswith('6') or code.startswith('5'):
        bs_code = f"sh.{code}"
    else:
        bs_code = f"sz.{code}"

    start = pd.to_datetime(signal_date) + timedelta(days=1)
    end = start + timedelta(days=n_days * 2 + 10)

    try:
        rs = bs.query_history_k_data_plus(
            bs_code, "date,close",
            start_date=start.strftime('%Y-%m-%d'),
            end_date=end.strftime('%Y-%m-%d'),
            frequency="d", adjustflag="2"
        )
        if rs.error_code != '0':
            return None

        df = rs.get_data()
        if df.empty:
            return None

        df['close'] = pd.to_numeric(df['close'], errors='coerce')
        df = df.dropna(subset=['close'])
        df = df[df['close'] > 0]

        if len(df) >= n_days:
            return float(df.iloc[n_days - 1]['close'])
        elif len(df) > 0:
            return float(df.iloc[-1]['close'])
        return None

    except Exception:
        return None


def run_signal_validation(config: dict) -> str:
    """
    主入口：验证历史信号的准确率
    返回报告文件路径
    """
    val_config = config.get('validation', {})
    if not val_config.get('enabled', False):
        logger.info("[信号验证] 未启用")
        return ""

    output_dir = config['paths']['output_dir']
    history_file = Path(output_dir) / "signal_history.csv"

    if not history_file.exists():
        logger.info("[信号验证] 无历史信号数据")
        return ""

    # 读取历史信号
    hist_df = pd.read_csv(history_file, encoding='utf-8-sig')
    if hist_df.empty:
        logger.info("[信号验证] 历史信号为空")
        return ""

    windows = val_config.get('windows', [5, 10, 20])
    green_threshold = val_config.get('green_success_threshold', 0.01)
    red_threshold = val_config.get('red_success_threshold', -0.01)
    output_file = val_config.get('output_file', 'output/信号验证报告.xlsx')

    # 只验证至少过了最大窗口天数的信号
    max_window = max(windows)
    today = pd.to_datetime(datetime.now().strftime('%Y-%m-%d'))
    hist_df['日期'] = pd.to_datetime(hist_df['日期'])

    # 筛选可验证的信号（发出后已过足够天数）
    verifiable = hist_df[
        (today - hist_df['日期']).dt.days >= max_window + 5
    ].copy()

    if verifiable.empty:
        logger.info(f"[信号验证] 暂无可验证信号（需等待 {max_window} 天后）")
        return ""

    logger.info(f"[信号验证] 可验证信号 {len(verifiable)} 条")

    # 登录 baostock
    lg = bs.login()
    if lg.error_code != '0':
        logger.error(f"[信号验证] baostock登录失败")
        return ""

    # 逐条验证
    results = []
    for idx, row in verifiable.iterrows():
        code = str(row['代码']).strip()
        signal_date = row['日期'].strftime('%Y-%m-%d')
        signal_price = row.get('当时价格')
        signal_color = row['信号灯']

        if pd.isna(signal_price) or signal_price <= 0:
            continue

        record = {
            '日期': signal_date,
            '代码': code,
            '名称': row.get('名称', ''),
            '信号灯': signal_color,
            '信号价格': signal_price,
        }

        for n in windows:
            future_price = _get_price_after_n_days(code, signal_date, n)
            if future_price is not None:
                change_pct = (future_price - signal_price) / signal_price
                record[f'{n}日后价格'] = round(future_price, 4)
                record[f'{n}日涨跌幅'] = round(change_pct, 4)

                if signal_color == '绿':
                    record[f'{n}日正确'] = '✓' if change_pct > green_threshold else '✗'
                elif signal_color == '红':
                    record[f'{n}日正确'] = '✓' if change_pct < red_threshold else '✗'
                else:
                    record[f'{n}日正确'] = '-'
            else:
                record[f'{n}日后价格'] = None
                record[f'{n}日涨跌幅'] = None
                record[f'{n}日正确'] = '-'

        results.append(record)
        time.sleep(0.3)

        if len(results) % 20 == 0:
            logger.info(f"  验证进度: {len(results)}/{len(verifiable)}")

    bs.logout()

    if not results:
        logger.warning("[信号验证] 无有效验证结果")
        return ""

    result_df = pd.DataFrame(results)

    # 统计准确率
    stats = []
    for color in ['绿', '红']:
        color_df = result_df[result_df['信号灯'] == color]
        if color_df.empty:
            continue
        for n in windows:
            col = f'{n}日正确'
            if col in color_df.columns:
                total = len(color_df[color_df[col].isin(['✓', '✗'])])
                correct = len(color_df[color_df[col] == '✓'])
                accuracy = correct / total if total > 0 else 0
                avg_change_col = f'{n}日涨跌幅'
                avg_change = color_df[avg_change_col].mean() if avg_change_col in color_df.columns else 0

                stats.append({
                    '信号类型': f"{'🟢绿灯' if color == '绿' else '🔴红灯'}",
                    '验证窗口': f'{n}天',
                    '信号总数': total,
                    '正确数': correct,
                    '准确率': round(accuracy, 4),
                    '平均涨跌幅': round(float(avg_change) if not pd.isna(avg_change) else 0, 4),
                })

    stats_df = pd.DataFrame(stats)

    # 写入报告
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(str(output_path), engine='xlsxwriter') as writer:
        if not stats_df.empty:
            stats_df.to_excel(writer, sheet_name='准确率汇总', index=False)

        result_df.to_excel(writer, sheet_name='验证明细', index=False)

        if not result_df.empty:
            code_stats = []
            for code in result_df['代码'].unique():
                code_df = result_df[result_df['代码'] == code]
                name = code_df['名称'].iloc[0]
                for n in windows:
                    col = f'{n}日正确'
                    if col in code_df.columns:
                        total = len(code_df[code_df[col].isin(['✓', '✗'])])
                        correct = len(code_df[code_df[col] == '✓'])
                        if total > 0:
                            code_stats.append({
                                '代码': code,
                                '名称': name,
                                '窗口': f'{n}天',
                                '信号数': total,
                                '正确数': correct,
                                '准确率': round(correct / total, 4),
                            })
            if code_stats:
                pd.DataFrame(code_stats).to_excel(writer, sheet_name='按品种统计', index=False)

    logger.info(f"[信号验证] 完成，报告: {output_path}")
    if not stats_df.empty:
        for _, s in stats_df.iterrows():
            logger.info(f"  {s['信号类型']} {s['验证窗口']}: "
                        f"准确率 {s['准确率']:.0%} ({s['正确数']}/{s['信号总数']})")

    return str(output_path)