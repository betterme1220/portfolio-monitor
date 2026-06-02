"""
信号报告生成 v3
- Sheet1: 股票池视角（准入状态 + 信号 + RSI/KDJ/MACD/换手率）
- Sheet2: 组合持仓视角（目标权重 / 偏离度 / 建议金额 / 优先级）
- 信号灯颜色：绿灯绿底、黄灯黄底、红灯红底、灰色无色
- RSI颜色：<30红色字体，>70绿色字体
"""
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def _calculate_target_weights(df: pd.DataFrame, columns: dict, config: dict) -> pd.DataFrame:
    """
    计算每只品种的目标权重和建议操作
    
    执行优先级（四级）：
    1. 风控项：跌破止损线 → 先减仓（2-3成）
    2. 仓位项：仓位过重/行业集中度过高 → 先降仓位（1-2成）
    3. 行业项：行业走弱/趋势下行 → 降行业暴露（1-2成）
    4. 个股项：偏离目标权重 → 最后调偏离较大的（0.5-1成）
    
    止损线标准：
    - 高波动题材股：5%-8%
    - 行业龙头/核心资产/ETF：8%-12%
    - 组合层面：单类资产回撤8%-12%收缩权益仓位
    """
    backtest_config = config.get('backtest', {})
    class_weights = backtest_config.get('class_weights', {})
    industry_config = config.get('industry', {})
    default_industry_max = industry_config.get('default_max', 0.15)
    industry_exceptions = industry_config.get('exceptions', {})
    alerts_config = config.get('alerts', {})
    single_max = alerts_config.get('single_position_max', 0.12)

    # 止损配置
    stop_loss_config = config.get('stop_loss', {})
    sl_high_vol = stop_loss_config.get('high_volatility', 0.08)    # 高波动题材：8%
    sl_core = stop_loss_config.get('core_asset', 0.12)             # 核心资产/ETF：12%
    sl_class_level = stop_loss_config.get('class_drawdown', 0.10)  # 单类资产回撤：10%

    code_col = columns['code']
    name_col = columns['name']
    type_col = columns['type']
    channel_col = columns['channel']
    position_col = columns.get('position_ratio', '仓位比例')
    market_value_col = columns.get('market_value', '持仓市值')
    industry_col = columns.get('industry', '行业')
    drawdown_col = columns.get('drawdown_pct', '回撤%')

    mask = df[channel_col].astype(str).str.strip() == '场内'
    field_df = df[mask].copy()

    if field_df.empty:
        return pd.DataFrame()

    total_value = df[market_value_col].sum()
    if total_value <= 0:
        total_value = 1

    # === 基础权重计算 ===
    type_counts = field_df.groupby(type_col)[code_col].count()
    field_df['资产类权重'] = field_df[type_col].map(class_weights).fillna(0)
    field_df['类内数量'] = field_df[type_col].map(type_counts).fillna(1)
    field_df['目标权重'] = field_df['资产类权重'] / field_df['类内数量']
    field_df['目标权重'] = field_df['目标权重'].clip(upper=single_max)
    field_df['当前权重'] = field_df[market_value_col] / total_value
    field_df['权重偏离'] = field_df['当前权重'] - field_df['目标权重']
    field_df['建议调仓金额'] = (field_df['权重偏离'] * total_value).round(0)

    # === 行业集中度 ===
    if industry_col in field_df.columns:
        industry_weight = field_df.groupby(industry_col)['当前权重'].sum()
        field_df['行业总权重'] = field_df[industry_col].map(industry_weight)
        field_df['行业上限'] = field_df[industry_col].map(
            lambda x: industry_exceptions.get(x, default_industry_max)
        )
        field_df['行业超限'] = field_df['行业总权重'] > field_df['行业上限']
    else:
        field_df['行业总权重'] = 0
        field_df['行业上限'] = default_industry_max
        field_df['行业超限'] = False

    # === 四级优先级判断 ===
    field_df['优先级'] = 4  # 默认最低
    field_df['优先级类别'] = '个股项'
    field_df['触发条件'] = ''
    field_df['建议比例'] = ''

    for idx, row in field_df.iterrows():
        code = str(row[code_col]).strip()
        asset_type = str(row.get(type_col, '')).strip()
        signal = row.get('信号灯', '灰')
        trend = str(row.get('趋势方向', '')).strip()
        drawdown = row.get(drawdown_col, 0)
        current_weight = row['当前权重']
        target_weight = row['目标权重']
        atr_text = str(row.get('ATR波动', '')).strip()

        if pd.isna(drawdown) or isinstance(drawdown, str):
            drawdown = 0.0
        else:
            drawdown = float(drawdown)

        # 判断是否高波动品种
        is_high_vol = False
        if atr_text and atr_text != 'nan':
            try:
                atr_ratio = float(atr_text.replace('×', ''))
                if atr_ratio > 1.5:
                    is_high_vol = True
            except (ValueError, TypeError):
                pass

        # 根据品种类型确定止损线
        if is_high_vol or '题材' in asset_type or '概念' in asset_type:
            stop_line = sl_high_vol  # 5%-8%
        else:
            stop_line = sl_core  # 8%-12%

        triggers = []
        priority = 4
        category = '个股项'
        ratio_text = '0.5成—1成'

        # --- 优先级1：风控项（跌破止损线） ---
        if drawdown <= -stop_line:
            triggers.append(f'回撤{drawdown*100:.1f}%跌破止损线-{stop_line*100:.0f}%')
            priority = 1
            category = '风控项'
            ratio_text = '2成—3成'

        # 连续走弱（红灯 + 趋势下降）
        if signal == '红' and trend == '下降' and priority > 1:
            triggers.append('红灯+趋势下降（连续走弱）')
            priority = 1
            category = '风控项'
            ratio_text = '2成—3成'

        # 高波动题材失控（高波动 + 红灯）
        if is_high_vol and signal == '红' and priority > 1:
            triggers.append('高波动题材失控')
            priority = 1
            category = '风控项'
            ratio_text = '2成—3成'

        # --- 优先级2：仓位项（仓位过重） ---
        if priority > 2:
            overweight = False

            # 单只仓位过重（超过单票上限）
            if current_weight > single_max:
                triggers.append(f'仓位{current_weight*100:.1f}%超单票上限{single_max*100:.0f}%')
                overweight = True

            # 行业集中度过高
            if row.get('行业超限', False):
                industry_name = str(row.get(industry_col, '')).strip()
                industry_w = row.get('行业总权重', 0)
                industry_limit = row.get('行业上限', default_industry_max)
                triggers.append(
                    f'行业{industry_name}集中{industry_w*100:.1f}%超限{industry_limit*100:.0f}%'
                )
                overweight = True

            # 超配高波动
            if is_high_vol and current_weight > target_weight * 1.3:
                triggers.append(f'高波动品种超配（当前{current_weight*100:.1f}%/目标{target_weight*100:.1f}%）')
                overweight = True

            if overweight:
                priority = 2
                category = '仓位项'
                ratio_text = '1成—2成'

        # --- 优先级3：行业项（行业走弱） ---
        if priority > 3:
            industry_weak = False

            # 趋势下降 + 信号非绿
            if trend == '下降' and signal != '绿':
                triggers.append(f'趋势下行')
                industry_weak = True

            # 明显弱于指数（布林位置很低但不够绿灯条件）
            boll_pos = row.get('布林位置%')
            if boll_pos is not None and not pd.isna(boll_pos):
                boll_pos = float(boll_pos)
                # 布林位置低但信号是灰/黄（说明其他条件不满足，可能是弱势下跌）
                if boll_pos < 20 and signal in ('灰', '黄') and trend == '下降':
                    triggers.append(f'布林{boll_pos:.0f}%低位+趋势下行（弱势）')
                    industry_weak = True

            if industry_weak:
                priority = 3
                category = '行业项'
                ratio_text = '1成—2成'

        # --- 优先级4：个股项（偏离目标权重） ---
        if priority == 4:
            deviation = abs(row['权重偏离'])
            if deviation > 0.02:
                triggers.append(f'偏离目标权重{row["权重偏离"]*100:+.1f}%')
                ratio_text = '0.5成—1成'
            elif deviation > 0.01:
                triggers.append(f'轻微偏离{row["权重偏离"]*100:+.1f}%')
                ratio_text = '0.5成'
            else:
                triggers.append('权重正常')
                ratio_text = '—'

        field_df.at[idx, '优先级'] = priority
        field_df.at[idx, '优先级类别'] = category
        field_df.at[idx, '触发条件'] = '；'.join(triggers) if triggers else '—'
        field_df.at[idx, '建议比例'] = ratio_text

    # === 建议动作（结合优先级和信号灯） ===
    def _action(row):
        priority = row['优先级']
        signal = row.get('信号灯', '灰')
        deviation = row['权重偏离']
        amount = abs(row['建议调仓金额'])

        if priority == 1:
            # 风控项：无条件减仓
            reduce_ratio = 0.25  # 2.5成
            return f'⚠️ 立即减仓 ≈{amount * reduce_ratio:.0f}元'

        elif priority == 2:
            # 仓位项：先降仓位
            reduce_ratio = 0.15  # 1.5成
            return f'⚠️ 降仓位 ≈{amount * reduce_ratio:.0f}元'

        elif priority == 3:
            # 行业项：降行业暴露
            reduce_ratio = 0.15
            if signal == '绿':
                return '行业弱但信号绿，暂持有观察'
            return f'↘ 降行业暴露 ≈{amount * reduce_ratio:.0f}元'

        else:
            # 个股项：根据信号灯方向
            adjust_ratio = 0.10  # 1成
            if deviation < -0.02 and signal == '绿':
                return f'↗ 建议买入 ≈{amount * adjust_ratio:.0f}元'
            elif deviation < -0.01 and signal in ('绿', '黄'):
                return f'→ 可考虑买入 ≈{amount * adjust_ratio * 0.5:.0f}元'
            elif deviation > 0.02 and signal == '红':
                return f'↘ 建议卖出 ≈{amount * adjust_ratio:.0f}元'
            elif deviation > 0.01 and signal in ('红', '黄'):
                return f'→ 可考虑卖出 ≈{amount * adjust_ratio * 0.5:.0f}元'
            else:
                return '持有观望'

    field_df['建议动作'] = field_df.apply(_action, axis=1)

    # === 排序：优先级 > 同级内按偏离绝对值降序 ===
    field_df['偏离绝对值'] = field_df['权重偏离'].abs()
    field_df = field_df.sort_values(
        ['优先级', '偏离绝对值'],
        ascending=[True, False]
    )
    field_df['执行优先级'] = range(1, len(field_df) + 1)

    return field_df


def generate_signal_report(df: pd.DataFrame, columns: dict, output_dir: str) -> str:
    """
    生成双Sheet信号观察表
    Sheet1: 股票池视角（含RSI/KDJ/MACD/换手率）
    Sheet2: 组合持仓视角
    """
    from config_loader import load_config
    config = load_config()

    code_col = columns['code']
    name_col = columns['name']
    type_col = columns['type']
    channel_col = columns['channel']
    position_col = columns.get('position_ratio', '仓位比例')
    market_value_col = columns.get('market_value', '持仓市值')
    status_col = columns.get('trade_status', '交易状态')
    special_col = columns.get('special_mark', '特殊标记')
    industry_col = columns.get('industry', '行业')

    mask = df[channel_col].astype(str).str.strip() == '场内'
    field_df = df[mask].copy()

    if field_df.empty:
        logger.warning("[信号报告] 无场内品种")
        return ""

    # ===== Sheet1: 股票池视角 =====
    sheet1_cols = [code_col, name_col, type_col]

    if industry_col in field_df.columns:
        sheet1_cols.append(industry_col)
    if status_col in field_df.columns:
        sheet1_cols.append(status_col)
    if special_col in field_df.columns:
        sheet1_cols.append(special_col)

    sheet1_cols += [
        '准入状态', '流动性', '市值分层',
        '布林位置%', '布林上轨', '布林下轨', '趋势方向', '量价信号',
        'ATR', 'ATR波动',
        'RSI', 'KDJ_K', 'KDJ_D', 'KDJ_J', 'KDJ信号',
        'MACD信号', '换手率', '换手率异常',
        '信号灯', '信号说明',
    ]

    sheet1_cols = [c for c in sheet1_cols if c in field_df.columns]
    sheet1_df = field_df[sheet1_cols].copy()

    signal_order = {'绿': 0, '黄': 1, '红': 2, '灰': 3}
    sheet1_df['排序'] = sheet1_df['信号灯'].map(signal_order).fillna(4)
    sheet1_df = sheet1_df.sort_values('排序').drop(columns='排序')



    # ===== Sheet2: 组合持仓视角 =====
    sheet2_df = _calculate_target_weights(df, columns, config)

    sheet2_cols = [code_col, name_col, type_col]
    if industry_col in sheet2_df.columns:
        sheet2_cols.append(industry_col)
    sheet2_cols += ['信号灯', '执行优先级', '优先级类别', '触发条件',
                    '目标权重', '当前权重', '权重偏离',
                    '建议动作', '建议比例']
    if '行业总权重' in sheet2_df.columns:
        sheet2_cols += ['行业总权重', '行业上限', '行业超限']

    sheet2_cols = [c for c in sheet2_cols if c in sheet2_df.columns]
    if not sheet2_df.empty:
        sheet2_df = sheet2_df[sheet2_cols]  # 已经排好序了

    # ===== 写入Excel =====
    today = datetime.now().strftime('%Y%m%d')
    output_path = Path(output_dir) / f"信号观察表_{today}.xlsx"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(str(output_path), engine='xlsxwriter') as writer:
        sheet1_df.to_excel(writer, sheet_name='股票池信号', index=False)

        if not sheet2_df.empty:
            sheet2_df.to_excel(writer, sheet_name='组合操作建议', index=False)

        workbook = writer.book

        # === 格式定义 ===
        green_fmt = workbook.add_format({'bg_color': '#C6EFCE', 'font_color': '#006100'})
        yellow_fmt = workbook.add_format({'bg_color': '#FFEB9C', 'font_color': '#9C5700'})
        red_fmt = workbook.add_format({'bg_color': '#FFC7CE', 'font_color': '#9C0006'})

        # RSI颜色：<30红字（超卖），>70绿字（超买）
        rsi_oversold_fmt = workbook.add_format({'font_color': '#9C0006', 'bold': True})
        rsi_overbought_fmt = workbook.add_format({'font_color': '#006100', 'bold': True})

        # KDJ信号颜色
        kdj_golden_fmt = workbook.add_format({'font_color': '#006100', 'bold': True})
        kdj_dead_fmt = workbook.add_format({'font_color': '#9C0006', 'bold': True})
        kdj_overbought_fmt = workbook.add_format({'font_color': '#9C5700'})
        kdj_oversold_fmt = workbook.add_format({'font_color': '#4472C4'})

        # MACD信号颜色
        macd_golden_fmt = workbook.add_format({'font_color': '#006100', 'bold': True})
        macd_dead_fmt = workbook.add_format({'font_color': '#9C0006', 'bold': True})

        # === Sheet1 格式化 ===
        ws1 = writer.sheets['股票池信号']
        n_rows = len(sheet1_df)

        # 信号灯整行上色
        if '信号灯' in sheet1_cols:
            signal_col_idx = sheet1_cols.index('信号灯')
            col_letter = chr(ord('A') + signal_col_idx)
            total_cols = len(sheet1_cols) - 1

            ws1.conditional_format(
                1, 0, n_rows, total_cols,
                {'type': 'formula', 'criteria': f'=${col_letter}2="\u7eff"', 'format': green_fmt}
            )
            ws1.conditional_format(
                1, 0, n_rows, total_cols,
                {'type': 'formula', 'criteria': f'=${col_letter}2="\u9ec4"', 'format': yellow_fmt}
            )
            ws1.conditional_format(
                1, 0, n_rows, total_cols,
                {'type': 'formula', 'criteria': f'=${col_letter}2="\u7ea2"', 'format': red_fmt}
            )

        # RSI条件格式
        if 'RSI' in sheet1_cols:
            rsi_col_idx = sheet1_cols.index('RSI')
            ws1.conditional_format(
                1, rsi_col_idx, n_rows, rsi_col_idx,
                {'type': 'cell', 'criteria': '<=', 'value': 30, 'format': rsi_oversold_fmt}
            )
            ws1.conditional_format(
                1, rsi_col_idx, n_rows, rsi_col_idx,
                {'type': 'cell', 'criteria': '>=', 'value': 70, 'format': rsi_overbought_fmt}
            )

        # KDJ信号条件格式
        if 'KDJ信号' in sheet1_cols:
            kdj_sig_idx = sheet1_cols.index('KDJ信号')
            ws1.conditional_format(
                1, kdj_sig_idx, n_rows, kdj_sig_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"\u91d1\u53c9"', 'format': kdj_golden_fmt}
            )
            ws1.conditional_format(
                1, kdj_sig_idx, n_rows, kdj_sig_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"\u6b7b\u53c9"', 'format': kdj_dead_fmt}
            )
            ws1.conditional_format(
                1, kdj_sig_idx, n_rows, kdj_sig_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"\u8d85\u4e70"', 'format': kdj_overbought_fmt}
            )
            ws1.conditional_format(
                1, kdj_sig_idx, n_rows, kdj_sig_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"\u8d85\u5356"', 'format': kdj_oversold_fmt}
            )

        # MACD信号条件格式
        if 'MACD信号' in sheet1_cols:
            macd_sig_idx = sheet1_cols.index('MACD信号')
            ws1.conditional_format(
                1, macd_sig_idx, n_rows, macd_sig_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"\u91d1\u53c9"', 'format': macd_golden_fmt}
            )
            ws1.conditional_format(
                1, macd_sig_idx, n_rows, macd_sig_idx,
                {'type': 'cell', 'criteria': '==', 'value': '"\u6b7b\u53c9"', 'format': macd_dead_fmt}
            )

        # 换手率异常条件格式（非空时红色高亮）
        if '换手率异常' in sheet1_cols:
            turn_abnormal_idx = sheet1_cols.index('换手率异常')
            turn_abnormal_fmt = workbook.add_format({'font_color': '#9C0006', 'bold': True})
            ws1.conditional_format(
                1, turn_abnormal_idx, n_rows, turn_abnormal_idx,
                {'type': 'cell', 'criteria': '!=', 'value': '""', 'format': turn_abnormal_fmt}
            )

        # 列宽调整
        ws1.set_column(0, 0, 10)   # 代码
        ws1.set_column(1, 1, 14)   # 名称
        for i, col_name in enumerate(sheet1_cols):
            if '说明' in col_name:
                ws1.set_column(i, i, 30)
            elif col_name in ('RSI', 'KDJ_K', 'KDJ_D', 'KDJ_J', '换手率'):
                ws1.set_column(i, i, 8)
            elif '信号' in col_name:
                ws1.set_column(i, i, 10)
            elif col_name == '换手率异常':
                ws1.set_column(i, i, 28)

        # === Sheet2 格式化 ===
        if not sheet2_df.empty:
            ws2 = writer.sheets['组合操作建议']
            pct_fmt = workbook.add_format({'num_format': '0.00%'})
            money_fmt = workbook.add_format({'num_format': '#,##0'})

            for col_idx, col_name in enumerate(sheet2_cols):
                if '权重' in col_name and '超限' not in col_name:
                    ws2.set_column(col_idx, col_idx, 12, pct_fmt)
                elif '金额' in col_name:
                    ws2.set_column(col_idx, col_idx, 14, money_fmt)

            if '信号灯' in sheet2_cols:
                s2_signal_idx = sheet2_cols.index('信号灯')
                n_rows2 = len(sheet2_df)
                ws2.conditional_format(
                    1, s2_signal_idx, n_rows2, s2_signal_idx,
                    {'type': 'cell', 'criteria': '==', 'value': '"\u7eff"', 'format': green_fmt}
                )
                ws2.conditional_format(
                    1, s2_signal_idx, n_rows2, s2_signal_idx,
                    {'type': 'cell', 'criteria': '==', 'value': '"\u9ec4"', 'format': yellow_fmt}
                )
                ws2.conditional_format(
                    1, s2_signal_idx, n_rows2, s2_signal_idx,
                    {'type': 'cell', 'criteria': '==', 'value': '"\u7ea2"', 'format': red_fmt}
                )

            if '行业超限' in sheet2_cols:
                exceed_idx = sheet2_cols.index('行业超限')
                n_rows2 = len(sheet2_df)
                ws2.conditional_format(
                    1, exceed_idx, n_rows2, exceed_idx,
                    {'type': 'cell', 'criteria': '==', 'value': 'TRUE', 'format': red_fmt}
                )

    signal_count = len(sheet1_df[sheet1_df['信号灯'] != '灰'])
    logger.info(f"[信号报告] 生成: {output_path}（{len(sheet1_df)} 只场内，{signal_count} 只有信号）")

    return str(output_path)


def append_signal_history(df: pd.DataFrame, columns: dict, output_dir: str):
    """追加今日信号到历史记录"""
    code_col = columns['code']
    name_col = columns['name']
    channel_col = columns['channel']

    mask = (df[channel_col].astype(str).str.strip() == '场内') & (df['信号灯'] != '灰')
    signal_df = df[mask].copy()

    if signal_df.empty:
        return

    today = datetime.now().strftime('%Y-%m-%d')
    records = []
    for _, row in signal_df.iterrows():
        price = 0
        lower = row.get('布林下轨')
        upper = row.get('布林上轨')
        if lower and upper:
            try:
                price = (float(lower) + float(upper)) / 2
            except (ValueError, TypeError):
                pass

        records.append({
            '日期': today,
            '代码': row[code_col],
            '名称': row[name_col],
            '信号灯': row['信号灯'],
            '信号说明': row['信号说明'],
            '当时价格': round(price, 4) if price > 0 else None,
            '布林位置%': row.get('布林位置%'),
            'RSI': row.get('RSI'),
            'KDJ信号': row.get('KDJ信号'),
            'MACD信号': row.get('MACD信号'),
        })

    new_df = pd.DataFrame(records)
    history_path = Path(output_dir) / "signal_history.csv"

    if history_path.exists():
        existing = pd.read_csv(history_path, encoding='utf-8-sig')
        existing['日期'] = existing['日期'].astype(str)
        new_df['日期'] = new_df['日期'].astype(str)
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=['日期', '代码'], keep='last')
    else:
        combined = new_df

    combined.to_csv(history_path, index=False, encoding='utf-8-sig')
    logger.info(f"[信号历史] 追加 {len(new_df)} 条 \u2192 {history_path}")