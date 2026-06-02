"""
ETF再平衡模块 v1
- 可配置触发频率（每周一 / 每月指定日）
- 读取目标权重（config class_weights + 类内等权）
- 计算当前权重与偏离
- 结合信号灯调整调仓量：绿灯全量、黄灯减半、红灯全量卖出
- 生成买卖数量（按100股取整）
- 输出：再平衡建议.xlsx
"""
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def _should_trigger(frequency: str, trigger_day: int = 26) -> bool:
    """
    判断今天是否触发再平衡
    frequency: 'weekly' / 'monthly'
    trigger_day: 月度触发日（默认26号）
    """
    today = datetime.now()

    if frequency == 'weekly':
        # 每周一触发
        return today.weekday() == 0
    elif frequency == 'monthly':
        return today.day == trigger_day
    elif frequency == 'always':
        # 强制执行（手动调用时）
        return True
    else:
        return False


def _calculate_target_weights(df: pd.DataFrame, columns: dict, config: dict) -> pd.DataFrame:
    """
    计算每只场内品种的目标权重
    逻辑：资产类权重 / 类内数量 = 单只目标权重
    """
    code_col = columns['code']
    name_col = columns['name']
    type_col = columns['type']
    channel_col = columns['channel']
    market_value_col = columns.get('market_value', '持仓市值')

    backtest_config = config.get('backtest', {})
    class_weights = backtest_config.get('class_weights', {})
    alerts_config = config.get('alerts', {})
    single_max = alerts_config.get('single_position_max', 0.12)

    # 只处理场内
    mask = df[channel_col].astype(str).str.strip() == '场内'
    field_df = df[mask].copy()

    if field_df.empty:
        return pd.DataFrame()

    # 总市值（含场外，用于计算权重基准）
    total_value = df[market_value_col].sum()
    if total_value <= 0:
        total_value = 1

    # 场内总市值
    field_total = field_df[market_value_col].sum()

    # 按类型分组计数
    type_counts = field_df.groupby(type_col)[code_col].count()

    field_df['资产类权重'] = field_df[type_col].map(class_weights).fillna(0)
    field_df['类内数量'] = field_df[type_col].map(type_counts).fillna(1).astype(int)
    field_df['目标权重'] = field_df['资产类权重'] / field_df['类内数量']
    field_df['目标权重'] = field_df['目标权重'].clip(upper=single_max)

    # 当前权重
    field_df['当前权重'] = field_df[market_value_col] / total_value
    field_df['权重偏离'] = field_df['当前权重'] - field_df['目标权重']
    field_df['偏离绝对值'] = field_df['权重偏离'].abs()

    return field_df


def _apply_signal_adjustment(row, deviation_threshold: float = 0.02) -> dict:
    """
    结合信号灯调整调仓方向和量
    返回 {方向, 调整系数, 原因}
    """
    deviation = row['权重偏离']
    abs_dev = abs(deviation)
    signal = row.get('信号灯', '灰')

    # 偏离不够大，不动
    if abs_dev < deviation_threshold:
        return {'方向': '持有', '调整系数': 0, '原因': f'偏离{abs_dev*100:.1f}%<阈值{deviation_threshold*100:.0f}%'}

    if deviation < 0:
        # 低配 → 需要买入
        if signal == '绿':
            return {'方向': '买入', '调整系数': 1.0, '原因': '绿灯+低配，全量买入'}
        elif signal == '黄':
            return {'方向': '买入', '调整系数': 0.5, '原因': '黄灯+低配，减半买入'}
        elif signal == '红':
            return {'方向': '持有', '调整系数': 0, '原因': '红灯+低配，暂不买入'}
        else:
            return {'方向': '买入', '调整系数': 0.25, '原因': '灰灯+低配，小量试探'}
    else:
        # 超配 → 需要卖出
        if signal == '红':
            return {'方向': '卖出', '调整系数': 1.0, '原因': '红灯+超配，全量卖出'}
        elif signal == '黄':
            return {'方向': '卖出', '调整系数': 0.5, '原因': '黄灯+超配，减半卖出'}
        elif signal == '绿':
            return {'方向': '持有', '调整系数': 0, '原因': '绿灯+超配，暂不卖出'}
        else:
            return {'方向': '卖出', '调整系数': 0.25, '原因': '灰灯+超配，小量减仓'}


def _calculate_trade_quantity(amount: float, price: float, direction: str, min_lot: int = 100) -> int:
    """
    计算交易数量（按100股取整）
    amount: 调仓金额（正数）
    price: 当前价格
    direction: '买入' / '卖出'
    """
    if price <= 0 or amount <= 0:
        return 0

    shares = amount / price
    # 向下取整到100股
    lots = int(shares // min_lot)
    return lots * min_lot


def generate_rebalance_report(df: pd.DataFrame, columns: dict, config: dict,
                              output_dir: str, force: bool = False) -> str:
    """
    主入口：生成ETF再平衡建议
    
    参数:
        df: 持仓DataFrame（已含信号灯列）
        columns: 列名映射
        config: 完整配置
        output_dir: 输出目录
        force: 是否强制执行（忽略频率判断）
    
    返回: 输出文件路径 或 空字符串
    """
    rebalance_config = config.get('rebalance', {})
    frequency = rebalance_config.get('frequency', 'weekly')
    trigger_day = rebalance_config.get('trigger_day', 26)
    deviation_threshold = rebalance_config.get('deviation_threshold', 0.02)
    min_trade_amount = rebalance_config.get('min_trade_amount', 500)
    cash_reserve_ratio = rebalance_config.get('cash_reserve', 0.15)

    # 频率判断
    if not force and not _should_trigger(frequency, trigger_day):
        logger.info(f"[再平衡] 今天不是触发日（{frequency}, day={trigger_day}），跳过")
        return ""

    code_col = columns['code']
    name_col = columns['name']
    type_col = columns['type']
    market_value_col = columns.get('market_value', '持仓市值')
    price_col = columns.get('current_price', '现价')

    # 计算目标权重
    field_df = _calculate_target_weights(df, columns, config)
    if field_df.empty:
        logger.warning("[再平衡] 无场内品种")
        return ""

    total_value = df[market_value_col].sum()
    if total_value <= 0:
        logger.warning("[再平衡] 总市值为0")
        return ""

    # 可用资金（扣除现金储备）
    available_value = total_value * (1 - cash_reserve_ratio)

    # 逐只计算
    records = []
    total_buy = 0
    total_sell = 0

    for idx, row in field_df.iterrows():
        code = str(row[code_col]).strip()
        name = str(row[name_col]).strip()
        asset_type = str(row[type_col]).strip()
        current_weight = row['当前权重']
        target_weight = row['目标权重']
        deviation = row['权重偏离']

        # 获取当前价格
        price = 0
        if price_col in row.index:
            try:
                price = float(row[price_col])
            except (ValueError, TypeError):
                price = 0

        # 如果没有现价列，尝试从市值和份额推算
        if price <= 0:
            market_value = row.get(market_value_col, 0)
            if pd.isna(market_value):
                market_value = 0
            # 无法确定价格，跳过数量计算
            price = 0

        # 信号灯调整
        adjustment = _apply_signal_adjustment(row, deviation_threshold)
        direction = adjustment['方向']
        coefficient = adjustment['调整系数']
        reason = adjustment['原因']

        # 计算调仓金额
        raw_amount = abs(deviation) * total_value
        adjusted_amount = raw_amount * coefficient

        # 最小交易金额过滤
        if adjusted_amount < min_trade_amount and direction != '持有':
            direction = '持有'
            reason += f'；金额{adjusted_amount:.0f}<{min_trade_amount}元'
            adjusted_amount = 0

        # 计算数量
        quantity = 0
        if price > 0 and adjusted_amount > 0:
            quantity = _calculate_trade_quantity(adjusted_amount, price, direction)
            # 重新计算实际金额
            actual_amount = quantity * price
        else:
            actual_amount = adjusted_amount

        if direction == '买入':
            total_buy += actual_amount
        elif direction == '卖出':
            total_sell += actual_amount

        # 优先级：偏离越大越优先，信号灯加权
        signal = row.get('信号灯', '灰')
        priority_score = abs(deviation) * 100
        if signal == '绿' and direction == '买入':
            priority_score *= 1.5
        elif signal == '红' and direction == '卖出':
            priority_score *= 1.5

        records.append({
            '代码': code,
            '名称': name,
            '类型': asset_type,
            '信号灯': signal,
            '当前权重': round(current_weight * 100, 2),
            '目标权重': round(target_weight * 100, 2),
            '偏离%': round(deviation * 100, 2),
            '方向': direction,
            '调仓金额': round(actual_amount, 0),
            '当前价格': round(price, 4) if price > 0 else '—',
            '交易数量': quantity if quantity > 0 else '—',
            '调整原因': reason,
            '优先级分': round(priority_score, 1),
        })

    result_df = pd.DataFrame(records)

    # 按优先级排序（先卖后买，同方向按优先级分降序）
    direction_order = {'卖出': 0, '买入': 1, '持有': 2}
    result_df['方向排序'] = result_df['方向'].map(direction_order).fillna(3)
    result_df = result_df.sort_values(['方向排序', '优先级分'], ascending=[True, False])
    result_df = result_df.drop(columns=['方向排序', '优先级分'])

    # 添加序号
    result_df.insert(0, '序号', range(1, len(result_df) + 1))

    # 汇总行
    summary_data = {
        '序号': '',
        '代码': '【汇总】',
        '名称': '',
        '类型': '',
        '信号灯': '',
        '当前权重': '',
        '目标权重': '',
        '偏离%': '',
        '方向': '',
        '调仓金额': '',
        '当前价格': '',
        '交易数量': '',
        '调整原因': f'买入总额≈{total_buy:.0f}元 | 卖出总额≈{total_sell:.0f}元 | 净现金流≈{total_sell - total_buy:.0f}元',
    }
    summary_row = pd.DataFrame([summary_data])
    result_df = pd.concat([result_df, summary_row], ignore_index=True)

    # 写入Excel
    today = datetime.now().strftime('%Y%m%d')
    output_path = Path(output_dir) / f"再平衡建议_{today}.xlsx"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(str(output_path), engine='xlsxwriter') as writer:
        result_df.to_excel(writer, sheet_name='再平衡建议', index=False)

        workbook = writer.book
        ws = writer.sheets['再平衡建议']

        # 格式
        header_fmt = workbook.add_format({
            'bold': True, 'bg_color': '#4472C4', 'font_color': 'white',
            'border': 1, 'text_wrap': True, 'valign': 'vcenter',
        })
        buy_fmt = workbook.add_format({'bg_color': '#C6EFCE', 'font_color': '#006100'})
        sell_fmt = workbook.add_format({'bg_color': '#FFC7CE', 'font_color': '#9C0006'})
        hold_fmt = workbook.add_format({'font_color': '#808080'})
        summary_fmt = workbook.add_format({'bold': True, 'bg_color': '#D9E2F3', 'border': 1})
        money_fmt = workbook.add_format({'num_format': '#,##0'})

        # 表头
        for col_idx, col_name in enumerate(result_df.columns):
            ws.write(0, col_idx, col_name, header_fmt)

        # 方向列条件格式
        n_rows = len(result_df)
        if '方向' in result_df.columns:
            dir_col_idx = result_df.columns.get_loc('方向')
            ws.conditional_format(
                1, dir_col_idx, n_rows - 1, dir_col_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"买入"', 'format': buy_fmt}
            )
            ws.conditional_format(
                1, dir_col_idx, n_rows - 1, dir_col_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"卖出"', 'format': sell_fmt}
            )
            ws.conditional_format(
                1, dir_col_idx, n_rows - 1, dir_col_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"持有"', 'format': hold_fmt}
            )

        # 信号灯列颜色
        green_fmt = workbook.add_format({'bg_color': '#C6EFCE', 'font_color': '#006100'})
        yellow_fmt = workbook.add_format({'bg_color': '#FFEB9C', 'font_color': '#9C5700'})
        red_fmt = workbook.add_format({'bg_color': '#FFC7CE', 'font_color': '#9C0006'})

        if '信号灯' in result_df.columns:
            sig_col_idx = result_df.columns.get_loc('信号灯')
            ws.conditional_format(
                1, sig_col_idx, n_rows - 1, sig_col_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"绿"', 'format': green_fmt}
            )
            ws.conditional_format(
                1, sig_col_idx, n_rows - 1, sig_col_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"黄"', 'format': yellow_fmt}
            )
            ws.conditional_format(
                1, sig_col_idx, n_rows - 1, sig_col_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"红"', 'format': red_fmt}
            )

        # 汇总行格式
        last_row = n_rows
        for col_idx in range(len(result_df.columns)):
            ws.write(last_row, col_idx, result_df.iloc[-1, col_idx], summary_fmt)

        # 列宽
        ws.set_column(0, 0, 5)    # 序号
        ws.set_column(1, 1, 10)   # 代码
        ws.set_column(2, 2, 16)   # 名称
        ws.set_column(3, 3, 12)   # 类型
        ws.set_column(4, 4, 7)    # 信号灯
        ws.set_column(5, 7, 9)    # 权重列
        ws.set_column(8, 8, 7)    # 方向
        ws.set_column(9, 9, 10)   # 金额
        ws.set_column(10, 10, 9)  # 价格
        ws.set_column(11, 11, 9)  # 数量
        ws.set_column(12, 12, 30) # 原因

        ws.freeze_panes(1, 0)

    action_count = len(result_df[result_df['方向'].isin(['买入', '卖出'])]) - 1  # 减去汇总行
    logger.info(
        f"[再平衡] 生成: {output_path}"
        f"（{action_count}只需操作，买入≈{total_buy:.0f}元，卖出≈{total_sell:.0f}元）"
    )

    return str(output_path)