import pandas as pd
import logging

logger = logging.getLogger(__name__)


def calculate_market_values(df, prices, columns, cash_codes):
    """更新市值：普通=数量×价格，现金类=成本价金额"""
    df = df.copy()
    code_col = columns['code']
    quantity_col = columns['quantity']
    cost_col = columns['cost_price']
    price_col = columns['latest_price']
    value_col = columns['market_value']

    updated = 0
    for idx, row in df.iterrows():
        code = str(row[code_col]).strip()
        if code in cash_codes:
            df.at[idx, value_col] = row[cost_col]
            df.at[idx, price_col] = None
        elif code in prices:
            price = prices[code]
            df.at[idx, price_col] = price
            df.at[idx, value_col] = row[quantity_col] * price
            updated += 1

    logger.info(f"更新 {updated} 只市值")
    return df


def calculate_position_ratios(df, columns):
    """仓位比例 = 单只市值 / 总市值"""
    df = df.copy()
    value_col = columns['market_value']
    ratio_col = columns['position_ratio']

    total = df[value_col].sum()
    if total > 0:
        df[ratio_col] = df[value_col] / total
    else:
        df[ratio_col] = 0

    logger.info(f"总市值: {total:,.2f} 元")
    return df


def calculate_pnl(df, columns, cash_codes):
    """浮动盈亏% = (最新价-成本价)/成本价"""
    df = df.copy()
    code_col = columns['code']
    cost_col = columns['cost_price']
    price_col = columns['latest_price']
    pnl_col = columns['pnl_pct']

    for idx, row in df.iterrows():
        code = str(row[code_col]).strip()
        if code in cash_codes:
            df.at[idx, pnl_col] = 0.0
        else:
            cost = row[cost_col]
            price = row[price_col]
            if pd.notna(price) and pd.notna(cost) and cost > 0:
                df.at[idx, pnl_col] = (price - cost) / cost
            else:
                df.at[idx, pnl_col] = None

    return df


def calculate_asset_allocation(df, columns):
    """按资产大类汇总"""
    asset_col = columns['asset_class']
    value_col = columns['market_value']

    summary = df.groupby(asset_col)[value_col].sum().reset_index()
    total = summary[value_col].sum()
    summary['当前比例'] = summary[value_col] / total if total > 0 else 0
    summary = summary.sort_values(value_col, ascending=False).reset_index(drop=True)
    return summary



def calculate_drawdown(df, columns, hwm: dict, cash_codes: list = None):
    """
    单只回撤% = (最新价 - 历史最高价) / 历史最高价
    回撤为负数或零，不会为正
    """
    df = df.copy()
    cash_codes = cash_codes or []
    code_col = columns['code']
    price_col = columns['latest_price']
    drawdown_col = columns['drawdown_pct']

    calculated = 0
    for idx, row in df.iterrows():
        code = str(row[code_col]).strip()
        if code in cash_codes:
            df.at[idx, drawdown_col] = 0.0
            continue

        price = row[price_col]
        high = hwm.get(code)

        if pd.notna(price) and high and high > 0:
            drawdown = (float(price) - float(high)) / float(high)
            # 回撤不会为正（当前价=历史最高时为0）
            df.at[idx, drawdown_col] = min(drawdown, 0.0)
            calculated += 1
        else:
            df.at[idx, drawdown_col] = None

    logger.info(f"计算回撤: {calculated} 只")
    return df