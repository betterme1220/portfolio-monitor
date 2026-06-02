"""
技术信号引擎 v4.1
- 股票池准入过滤（交易状态/特殊标记）
- 布林线 + 量价确认 + ATR波动率
- RSI / KDJ / MACD / 换手率异常检测
- 趋势判断
- 特殊情况覆盖
- 市值分层 + 流动性等级
- 生成信号灯
"""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


# ============================================================
# 技术指标计算
# ============================================================

def calculate_bollinger(history_df: pd.DataFrame, window: int = 20, std_dev: float = 2.0) -> dict:
    """计算布林线，返回 {upper, lower, middle, position_pct} 或 None"""
    if len(history_df) < window:
        return None

    closes = history_df['close'].astype(float)
    ma = closes.rolling(window=window).mean()
    std = closes.rolling(window=window).std()
    upper = ma + std_dev * std
    lower = ma - std_dev * std

    current_price = closes.iloc[-1]
    upper_val = upper.iloc[-1]
    lower_val = lower.iloc[-1]
    middle_val = ma.iloc[-1]

    if pd.isna(upper_val) or pd.isna(lower_val):
        return None

    band_width = upper_val - lower_val
    if band_width > 0:
        position_pct = (current_price - lower_val) / band_width * 100
    else:
        position_pct = 50.0

    return {
        'upper': round(float(upper_val), 4),
        'lower': round(float(lower_val), 4),
        'middle': round(float(middle_val), 4),
        'position_pct': round(float(position_pct), 1),
        'current_price': round(float(current_price), 4),
    }


def calculate_atr(history_df: pd.DataFrame, window: int = 14) -> dict:
    """
    计算ATR及波动率状态
    返回 {atr, atr_pct, atr_avg, is_high_volatility}
    """
    if len(history_df) < window * 3:
        return None

    df = history_df.copy()

    high_col = None
    low_col = None
    close_col = None

    for col in df.columns:
        col_lower = col.lower()
        if col_lower in ('high', '最高价', '最高'):
            high_col = col
        elif col_lower in ('low', '最低价', '最低'):
            low_col = col
        elif col_lower in ('close', '收盘价', '收盘'):
            close_col = col

    if close_col is None:
        close_col = 'close' if 'close' in df.columns else None

    if high_col is None or low_col is None:
        if close_col is None:
            return None
        close = df[close_col].astype(float)
        daily_change = close.diff().abs()
        atr = daily_change.rolling(window=window).mean()
        current_atr = atr.iloc[-1]
        current_price = close.iloc[-1]

        if pd.isna(current_atr) or current_price <= 0:
            return None

        atr_pct = current_atr / current_price
        atr_avg = atr.iloc[:-window].mean() if len(atr) > window * 2 else atr.mean()
        if pd.isna(atr_avg) or atr_avg <= 0:
            atr_avg = current_atr
        ratio = current_atr / atr_avg

        return {
            'atr': round(float(current_atr), 4),
            'atr_pct': round(float(atr_pct), 4),
            'atr_avg': round(float(atr_avg), 4),
            'atr_ratio': round(float(ratio), 2),
            'is_high_volatility': ratio > 1.5,
        }

    high = df[high_col].astype(float)
    low = df[low_col].astype(float)
    close = df[close_col].astype(float)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=window).mean()
    current_atr = atr.iloc[-1]
    current_price = close.iloc[-1]

    if pd.isna(current_atr) or current_price <= 0:
        return None

    atr_pct = current_atr / current_price
    atr_avg = atr.iloc[:-window].mean() if len(atr) > window * 2 else atr.mean()
    if pd.isna(atr_avg) or atr_avg <= 0:
        atr_avg = current_atr

    ratio = current_atr / atr_avg

    return {
        'atr': round(float(current_atr), 4),
        'atr_pct': round(float(atr_pct), 4),
        'atr_avg': round(float(atr_avg), 4),
        'atr_ratio': round(float(ratio), 2),
        'is_high_volatility': ratio > 1.5,
    }


def calculate_volume_signal(history_df: pd.DataFrame, window: int = 20) -> dict:
    """
    计算量价信号
    返回 {volume_ratio, is_shrink, is_expand, avg_amount_wan}
    """
    if 'volume' not in history_df.columns or len(history_df) < window:
        return None

    vol = history_df['volume'].astype(float)
    close = history_df['close'].astype(float)

    vol_ma = vol.rolling(window=window).mean()
    current_vol = vol.iloc[-1]
    avg_vol = vol_ma.iloc[-1]

    if pd.isna(avg_vol) or avg_vol <= 0:
        return None

    ratio = current_vol / avg_vol

    amount = vol * close
    avg_amount = amount.rolling(window=window).mean().iloc[-1]
    if pd.isna(avg_amount):
        avg_amount = 0
    avg_amount_wan = avg_amount / 10000

    result = {
        'volume_ratio': round(float(ratio), 2),
        'is_shrink': ratio < 0.7,
        'is_expand': ratio > 1.5,
        'avg_amount_wan': round(float(avg_amount_wan), 0),
    }

    if 'turn' in history_df.columns or 'turnover_rate' in history_df.columns:
        turn_col = 'turn' if 'turn' in history_df.columns else 'turnover_rate'
        turn = history_df[turn_col].astype(float)
        turn_ma = turn.rolling(window=window).mean()
        current_turn = turn.iloc[-1]
        avg_turn = turn_ma.iloc[-1]
        if not pd.isna(avg_turn) and avg_turn > 0:
            result['turnover_ratio'] = round(float(current_turn / avg_turn), 2)

    return result


def calculate_rsi(history_df: pd.DataFrame, window: int = 14) -> dict:
    """
    计算RSI
    返回 {rsi, is_oversold(<30), is_overbought(>70)}
    """
    if len(history_df) < window + 5:
        return None

    closes = history_df['close'].astype(float)
    delta = closes.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()

    for i in range(window, len(avg_gain)):
        if not pd.isna(avg_gain.iloc[i - 1]):
            avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (window - 1) + gain.iloc[i]) / window
            avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (window - 1) + loss.iloc[i]) / window

    current_avg_loss = avg_loss.iloc[-1]
    if pd.isna(current_avg_loss) or current_avg_loss == 0:
        current_rsi = 100.0 if avg_gain.iloc[-1] > 0 else 50.0
    else:
        rs = avg_gain.iloc[-1] / current_avg_loss
        current_rsi = 100 - (100 / (1 + rs))

    if pd.isna(current_rsi):
        return None

    return {
        'rsi': round(float(current_rsi), 1),
        'is_oversold': current_rsi <= 30,
        'is_overbought': current_rsi >= 70,
    }


def calculate_kdj(history_df: pd.DataFrame, n: int = 9, m1: int = 3, m2: int = 3) -> dict:
    """
    计算KDJ
    返回 {k, d, j, golden_cross, dead_cross, is_overbought(>80), is_oversold(<20)}
    """
    if len(history_df) < n + m1 + m2 + 5:
        return None

    df = history_df.copy()

    high_col = None
    low_col = None
    close_col = None
    for col in df.columns:
        cl = col.lower()
        if cl in ('high', '最高价', '最高'):
            high_col = col
        elif cl in ('low', '最低价', '最低'):
            low_col = col
        elif cl in ('close', '收盘价', '收盘'):
            close_col = col

    if close_col is None:
        close_col = 'close' if 'close' in df.columns else None
    if close_col is None:
        return None

    close = df[close_col].astype(float)

    if high_col and low_col:
        high = df[high_col].astype(float)
        low = df[low_col].astype(float)
    else:
        high = close
        low = close

    low_n = low.rolling(window=n).min()
    high_n = high.rolling(window=n).max()
    denom = high_n - low_n
    denom = denom.replace(0, np.nan)
    rsv = (close - low_n) / denom * 100
    rsv = rsv.fillna(50)

    k_values = [50.0]
    d_values = [50.0]

    for i in range(1, len(rsv)):
        rv = rsv.iloc[i]
        if pd.isna(rv):
            rv = 50.0
        k_val = (m1 - 1) / m1 * k_values[-1] + 1 / m1 * rv
        d_val = (m2 - 1) / m2 * d_values[-1] + 1 / m2 * k_val
        k_values.append(k_val)
        d_values.append(d_val)

    current_k = k_values[-1]
    current_d = d_values[-1]
    current_j = 3 * current_k - 2 * current_d

    prev_k = k_values[-2] if len(k_values) >= 2 else current_k
    prev_d = d_values[-2] if len(d_values) >= 2 else current_d

    golden_cross = prev_k <= prev_d and current_k > current_d
    dead_cross = prev_k >= prev_d and current_k < current_d

    return {
        'k': round(float(current_k), 1),
        'd': round(float(current_d), 1),
        'j': round(float(current_j), 1),
        'golden_cross': golden_cross,
        'dead_cross': dead_cross,
        'is_overbought': current_k > 80 and current_d > 80,
        'is_oversold': current_k < 20 and current_d < 20,
    }


def calculate_macd(history_df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
    """
    计算MACD
    只关心：零轴上方是否出现金叉/死叉
    返回 {dif, dea, macd_hist, above_zero_golden, above_zero_dead}
    """
    if len(history_df) < slow + signal + 5:
        return None

    closes = history_df['close'].astype(float)

    ema_fast = closes.ewm(span=fast, adjust=False).mean()
    ema_slow = closes.ewm(span=slow, adjust=False).mean()

    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    macd_hist = 2 * (dif - dea)

    current_dif = dif.iloc[-1]
    current_dea = dea.iloc[-1]
    prev_dif = dif.iloc[-2] if len(dif) >= 2 else current_dif
    prev_dea = dea.iloc[-2] if len(dea) >= 2 else current_dea

    if pd.isna(current_dif):
        return None

    golden_cross = prev_dif <= prev_dea and current_dif > current_dea
    dead_cross = prev_dif >= prev_dea and current_dif < current_dea

    above_zero = current_dif > 0 and current_dea > 0

    return {
        'dif': round(float(current_dif), 4),
        'dea': round(float(current_dea), 4),
        'macd_hist': round(float(macd_hist.iloc[-1]), 4),
        'above_zero_golden': golden_cross and above_zero,
        'above_zero_dead': dead_cross and above_zero,
    }


def calculate_turnover(history_df: pd.DataFrame, lookback_days: int = 250) -> dict:
    """
    换手率异常检测（基于近一年历史对比）

    逻辑：
    - 收集近250个交易日换手率作为基准
    - 当天换手率 > 均值 + 2倍标准差 → 异常高换手
    - 只报异常高换手率，正常/偏低不报警

    返回 dict:
        {
            'current': 当天换手率(%),
            'mean_1y': 一年均值(%),
            'std_1y': 一年标准差,
            'threshold': 异常阈值 (mean + 2*std),
            'is_abnormal_high': bool,
            'percentile': 当天在一年中的百分位,
            'level': '异常高' / '偏高' / '正常' / '偏低',
        }
    或 None
    """
    turn_col = None
    for col in history_df.columns:
        if col.lower() in ('turn', 'turnover_rate', '换手率'):
            turn_col = col
            break

    if turn_col is None:
        return None

    turn = history_df[turn_col].astype(float).dropna()

    if len(turn) < 20:
        return None

    current_turn = turn.iloc[-1]
    if pd.isna(current_turn):
        return None

    # 取近一年数据作为基准（不含当天）
    if len(turn) > lookback_days + 1:
        baseline = turn.iloc[-(lookback_days + 1):-1]
    else:
        baseline = turn.iloc[:-1]

    if len(baseline) < 20:
        return {
            'current': round(float(current_turn), 2),
            'mean_1y': None,
            'std_1y': None,
            'threshold': None,
            'is_abnormal_high': False,
            'percentile': None,
            'level': '数据不足',
        }

    mean_val = baseline.mean()
    std_val = baseline.std()
    threshold = mean_val + 2 * std_val
    high_line = mean_val + 1 * std_val
    low_line = mean_val - 1 * std_val

    # 百分位
    percentile = (baseline < current_turn).sum() / len(baseline) * 100

    # 分级判断
    if current_turn > threshold:
        level = '异常高'
    elif current_turn > high_line:
        level = '偏高'
    elif current_turn < low_line:
        level = '偏低'
    else:
        level = '正常'

    return {
        'current': round(float(current_turn), 2),
        'mean_1y': round(float(mean_val), 2),
        'std_1y': round(float(std_val), 2),
        'threshold': round(float(threshold), 2),
        'is_abnormal_high': current_turn > threshold,
        'percentile': round(float(percentile), 1),
        'level': level,
    }


# ============================================================
# 趋势 / 板块 / 流动性
# ============================================================

def calculate_trend(history_df: pd.DataFrame, ma_period: int = 60,
                    slope_days: int = 5, up_threshold: float = 0.001,
                    down_threshold: float = -0.001) -> str:
    """趋势判断：60日均线斜率"""
    if len(history_df) < ma_period + slope_days:
        return '数据不足'

    closes = history_df['close'].astype(float)
    ma = closes.rolling(window=ma_period).mean()
    recent_ma = ma.iloc[-slope_days:]

    if recent_ma.isna().any():
        return '数据不足'

    slope = (recent_ma.iloc[-1] - recent_ma.iloc[0]) / recent_ma.iloc[0]

    if slope > up_threshold:
        return '上升'
    elif slope < down_threshold:
        return '下降'
    else:
        return '震荡'


def _determine_board(code: str) -> str:
    """判断板块"""
    if code.startswith('688'):
        return '科创板'
    elif code.startswith('3'):
        return '创业板'
    elif code.startswith('5') or code.startswith('1'):
        return 'ETF'
    else:
        return '主板'


def _determine_liquidity(avg_amount_wan: float, asset_type: str, pool_config: dict) -> str:
    """判断流动性等级"""
    liquidity_config = pool_config.get('liquidity', {})

    type_key = '默认'
    if '宽基' in asset_type:
        type_key = '宽基'
    elif '行业' in asset_type or '主题' in asset_type:
        type_key = '行业ETF'
    elif '债' in asset_type:
        type_key = '债券'
    elif asset_type in ('股票', '个股'):
        type_key = '股票'

    thresholds = liquidity_config.get(type_key, liquidity_config.get('默认', {'high': 5000, 'medium': 1000}))
    high_th = thresholds.get('high', 5000)
    medium_th = thresholds.get('medium', 1000)

    if avg_amount_wan >= high_th:
        return '高'
    elif avg_amount_wan >= medium_th:
        return '中'
    else:
        return '低'


def _determine_market_cap_tier(market_value: float, board: str, pool_config: dict) -> str:
    """判断市值分层（暂用板块代替）"""
    return '待补充'


# ============================================================
# 信号灯综合判断
# ============================================================

def generate_signal(boll_result: dict, trend: str, vol_signal: dict, atr_result: dict,
                    drawdown_pct: float, position_ratio: float,
                    target_position: float, signal_rules: dict,
                    atr_config: dict) -> tuple:
    """
    综合判断信号灯（含量价确认 + ATR波动率）
    返回: (颜色, 说明文字)
    """
    if boll_result is None:
        return ('灰', '历史数据不足')

    boll_pos = boll_result['position_pct']
    green_rules = signal_rules.get('green', {})
    red_rules = signal_rules.get('red', {})

    has_target = target_position is not None and target_position > 0
    reasons = []

    # ===== 绿灯逻辑 =====
    green_score = 0

    boll_max = green_rules.get('boll_position_max', 20)
    if boll_pos <= boll_max:
        green_score += 1
        reasons.append(f'布林{boll_pos:.0f}%≤{boll_max}%')

    dd_max = green_rules.get('drawdown_max', -0.03)
    if drawdown_pct is not None and drawdown_pct <= dd_max:
        green_score += 1
        reasons.append(f'回撤{drawdown_pct*100:.1f}%')

    if vol_signal and vol_signal.get('is_shrink'):
        green_score += 1
        ratio_val = vol_signal.get('volume_ratio', 0)
        reasons.append(f'缩量{ratio_val:.1f}x')

    if has_target:
        if position_ratio < target_position:
            green_score += 1
            reasons.append(f'仓位{position_ratio*100:.1f}%<目标{target_position*100:.1f}%')
    else:
        if trend == '下降':
            green_score += 1
            reasons.append('趋势下降')

    if green_score >= 3:
        volatility_threshold = atr_config.get('volatility_threshold', 1.5)
        if atr_result and atr_result.get('is_high_volatility'):
            atr_ratio = atr_result['atr_ratio']
            return ('黄', f'信号达标但波动偏大(ATR×{atr_ratio:.1f})：' + '；'.join(reasons))
        return ('绿', '建议关注加仓：' + '；'.join(reasons))

    # ===== 红灯逻辑 =====
    red_score = 0
    red_reasons = []

    boll_min = red_rules.get('boll_position_min', 80)
    if boll_pos >= boll_min:
        red_score += 1
        red_reasons.append(f'布林{boll_pos:.0f}%≥{boll_min}%')

    if vol_signal and vol_signal.get('is_expand'):
        red_score += 1
        ratio_val = vol_signal.get('volume_ratio', 0)
        red_reasons.append(f'放量{ratio_val:.1f}x')

    if has_target:
        above_ratio = red_rules.get('position_above_target_ratio', 1.2)
        if position_ratio > target_position * above_ratio:
            red_score += 1
            red_reasons.append(f'仓位超目标×{above_ratio}')
    else:
        if boll_pos >= 90 and trend == '上升':
            red_score += 1
            red_reasons.append('高位+趋势上升')

    if red_score >= 2:
        return ('红', '建议关注减仓：' + '；'.join(red_reasons))

    # ===== 黄灯 =====
    if green_score >= 2:
        return ('黄', '接近加仓条件：' + '；'.join(reasons[:2]))
    if red_score >= 1 and boll_pos >= 70:
        return ('黄', '接近减仓条件：' + '；'.join(red_reasons[:1]))

    # ===== 灰灯 =====
    return ('灰', f'布林{boll_pos:.0f}%，趋势{trend}')


# ============================================================
# 主入口
# ============================================================

def run_signal_engine(portfolio_df, history_data: dict, columns: dict,
                      cash_codes: list, signal_config: dict) -> pd.DataFrame:
    """
    主入口：为持仓表中的场内品种计算信号
    """
    df = portfolio_df.copy()
    code_col = columns['code']
    channel_col = columns['channel']
    type_col = columns['type']
    drawdown_col = columns.get('drawdown_pct', '回撤%')
    position_col = columns.get('position_ratio', '仓位比例')
    target_col = columns.get('target_position', '目标仓位')
    status_col = columns.get('trade_status', '交易状态')
    special_col = columns.get('special_mark', '特殊标记')
    market_value_col = columns.get('market_value', '持仓市值')

    boll_config = signal_config.get('bollinger', {})
    trend_config = signal_config.get('trend', {})
    rules = signal_config.get('rules', {})
    min_days = signal_config.get('history', {}).get('min_days', 120)
    exclude_types = signal_config.get('exclude_types', [])
    include_channels = signal_config.get('include_channels', ['场内'])

    from config_loader import load_config
    full_config = load_config()
    pool_config = full_config.get('pool', {})
    atr_config = full_config.get('atr', {})
    special_override = pool_config.get('special_override', {})

    # 初始化列
    df['布林上轨'] = None
    df['布林下轨'] = None
    df['布林位置%'] = None
    df['趋势方向'] = None
    df['量价信号'] = None
    df['ATR'] = None
    df['ATR波动'] = None
    df['RSI'] = None
    df['KDJ_K'] = None
    df['KDJ_D'] = None
    df['KDJ_J'] = None
    df['KDJ信号'] = ''
    df['MACD信号'] = ''
    df['换手率'] = None
    df['换手率异常'] = ''
    df['流动性'] = None
    df['市值分层'] = None
    df['信号灯'] = '灰'
    df['信号说明'] = ''
    df['准入状态'] = ''

    count = {'绿': 0, '黄': 0, '红': 0, '灰': 0}

    for idx, row in df.iterrows():
        code = str(row[code_col]).strip()

        # === 基础过滤 ===
        if code in cash_codes:
            df.at[idx, '信号说明'] = '现金类不参与'
            df.at[idx, '准入状态'] = '排除'
            count['灰'] += 1
            continue

        channel = str(row.get(channel_col, '')).strip()
        if channel not in include_channels:
            df.at[idx, '信号说明'] = '非场内不参与'
            df.at[idx, '准入状态'] = '排除'
            count['灰'] += 1
            continue

        asset_type = str(row.get(type_col, '')).strip()
        if asset_type in exclude_types:
            df.at[idx, '信号说明'] = f'{asset_type}不参与'
            df.at[idx, '准入状态'] = '排除'
            count['灰'] += 1
            continue

        # === 股票池准入 ===
        trade_status = str(row.get(status_col, '')).strip()
        if not trade_status or trade_status == 'nan':
            trade_status = '可交易'

        if trade_status == '禁入':
            df.at[idx, '信号灯'] = '灰'
            df.at[idx, '信号说明'] = '禁入状态，不交易'
            df.at[idx, '准入状态'] = '禁入'
            count['灰'] += 1
            continue

        if trade_status == '观察':
            df.at[idx, '准入状态'] = '观察'
        else:
            df.at[idx, '准入状态'] = '可交易'

        # === 特殊标记覆盖 ===
        special_mark = str(row.get(special_col, '')).strip()
        if special_mark and special_mark != 'nan' and special_mark in special_override:
            override = special_override[special_mark]
            color = override.get('signal', '灰')
            reason = override.get('reason', special_mark)
            df.at[idx, '信号灯'] = color
            df.at[idx, '信号说明'] = f'[特殊]{reason}'
            count[color] += 1
            continue

        # === 获取历史数据 ===
        hist = history_data.get(code)
        # ETF放宽最低天数要求（60天即可）
        actual_min_days = 60 if 'ETF' in asset_type else min_days
        if hist is None or len(hist) < actual_min_days:
            days_have = len(hist) if hist is not None else 0
            df.at[idx, '信号说明'] = f'历史{days_have}天<{actual_min_days}天'
            count['灰'] += 1
            continue


        # === 计算技术指标 ===
        boll = calculate_bollinger(hist, window=boll_config.get('window', 20), std_dev=boll_config.get('std_dev', 2.0))
        atr_result = calculate_atr(hist, window=atr_config.get('window', 14))
        vol_signal = calculate_volume_signal(hist, window=boll_config.get('window', 20))
        trend = calculate_trend(hist, ma_period=trend_config.get('ma_period', 60), slope_days=trend_config.get('slope_days', 5), up_threshold=trend_config.get('up_threshold', 0.001), down_threshold=trend_config.get('down_threshold', -0.001))
        rsi_result = calculate_rsi(hist, window=14)
        kdj_result = calculate_kdj(hist)
        macd_result = calculate_macd(hist)
        turn_result = calculate_turnover(hist)

        # === 填入RSI ===
        if rsi_result:
            df.at[idx, 'RSI'] = rsi_result['rsi']

        # === 填入KDJ ===
        if kdj_result:
            df.at[idx, 'KDJ_K'] = kdj_result['k']
            df.at[idx, 'KDJ_D'] = kdj_result['d']
            df.at[idx, 'KDJ_J'] = kdj_result['j']
            if kdj_result['golden_cross']:
                df.at[idx, 'KDJ信号'] = '金叉'
            elif kdj_result['dead_cross']:
                df.at[idx, 'KDJ信号'] = '死叉'
            elif kdj_result['is_overbought']:
                df.at[idx, 'KDJ信号'] = '超买'
            elif kdj_result['is_oversold']:
                df.at[idx, 'KDJ信号'] = '超卖'
            else:
                df.at[idx, 'KDJ信号'] = '—'

        # === 填入MACD ===
        if macd_result:
            if macd_result['above_zero_golden']:
                df.at[idx, 'MACD信号'] = '金叉'
            elif macd_result['above_zero_dead']:
                df.at[idx, 'MACD信号'] = '死叉'
            else:
                df.at[idx, 'MACD信号'] = '—'

        # === 换手率异常检测 ===
        if turn_result is not None:
            df.at[idx, '换手率'] = turn_result['current']
            if turn_result['is_abnormal_high']:
                df.at[idx, '换手率异常'] = (
                    f"⚠异常高({turn_result['current']}%，"
                    f"阈值{turn_result['threshold']}%，"
                    f"近一年{turn_result['percentile']:.0f}%分位)"
                )

        # === 流动性 ===
        liquidity = '中'
        if vol_signal and vol_signal.get('avg_amount_wan'):
            liquidity = _determine_liquidity(vol_signal['avg_amount_wan'], asset_type, pool_config)
        df.at[idx, '流动性'] = liquidity

        # === 市值分层 ===
        df.at[idx, '市值分层'] = _determine_board(code)

        # === 填入布林 ===
        if boll:
            df.at[idx, '布林上轨'] = boll['upper']
            df.at[idx, '布林下轨'] = boll['lower']
            df.at[idx, '布林位置%'] = boll['position_pct']
        df.at[idx, '趋势方向'] = trend

        # === 填入ATR ===
        if atr_result:
            df.at[idx, 'ATR'] = f"{atr_result['atr_pct']*100:.1f}%"
            df.at[idx, 'ATR波动'] = f"×{atr_result['atr_ratio']:.1f}"

        # === 填入量价 ===
        if vol_signal:
            rv = vol_signal.get('volume_ratio', 0)
            if vol_signal.get('is_shrink'):
                df.at[idx, '量价信号'] = f'缩量{rv:.1f}x'
            elif vol_signal.get('is_expand'):
                df.at[idx, '量价信号'] = f'放量{rv:.1f}x'
            else:
                df.at[idx, '量价信号'] = f'正常{rv:.1f}x'

        # === 回撤和仓位 ===
        drawdown = row.get(drawdown_col)
        if pd.isna(drawdown) if not isinstance(drawdown, str) else True:
            drawdown = 0.0
        else:
            drawdown = float(drawdown)

        position = row.get(position_col, 0)
        if pd.isna(position) if not isinstance(position, str) else True:
            position = 0.0
        else:
            position = float(position)

        target = 0.0
        if target_col in df.columns:
            target_val = row.get(target_col)
            if target_val is not None and not (isinstance(target_val, float) and pd.isna(target_val)):
                try:
                    target = float(target_val)
                except (ValueError, TypeError):
                    target = 0.0

        # === 生成信号 ===
        color, text = generate_signal(boll, trend, vol_signal, atr_result, drawdown, position, target, rules, atr_config)

        # === RSI/KDJ辅助确认 ===
        if color == '绿' and rsi_result and rsi_result['is_overbought']:
            color = '黄'
            text = f'[RSI>{rsi_result["rsi"]:.0f}超买]{text}'

        if color == '灰' and rsi_result and rsi_result.get('is_oversold'):
            if kdj_result and kdj_result.get('golden_cross'):
                color = '黄'
                text = f'RSI超卖{rsi_result["rsi"]:.0f}+KDJ金叉'

        # === 换手率异常影响信号 ===
        if turn_result and turn_result.get('is_abnormal_high'):
            if color == '绿':
                color = '黄'
                text = f'[换手率异常高{turn_result["current"]}%]{text}'
            elif color in ('灰', '黄'):
                text += f'；换手率异常高{turn_result["current"]}%'

        # === 流动性/状态降级 ===
        if liquidity == '低' and color == '绿':
            color = '黄'
            text = f'[低流动性]{text}'

        if trade_status == '观察' and color == '绿':
            color = '黄'
            text = f'[观察中]{text}'

        df.at[idx, '信号灯'] = color
        df.at[idx, '信号说明'] = text
        count[color] += 1

    logger.info(f"[信号引擎] 绿{count['绿']} 黄{count['黄']} 红{count['红']} 灰{count['灰']}")
    return df