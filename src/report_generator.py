import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


def safe_excel_value(v):
    """把 NaN / INF / -INF 转成 None，避免 xlsxwriter 报错"""
    try:
        if pd.isna(v):
            return None
        if isinstance(v, (int, float, np.integer, np.floating)) and not np.isfinite(v):
            return None
        return v
    except Exception:
        return None


def write_safe(ws, row, col, value, cell_format=None):
    """安全写入 Excel 单元格"""
    value = safe_excel_value(value)

    if value is None:
        ws.write_blank(row, col, None, cell_format)
    else:
        ws.write(row, col, value, cell_format)


def generate_daily_report(df, allocation_df, alerts, config, quick_mode=False):
    """生成Excel监控报告（含条件格式高亮）"""
    output_dir = Path(config['paths']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    today = datetime.now().strftime("%Y%m%d_%H%M")
    mode_tag = "快速" if quick_mode else "完整"
    output_path = output_dir / f"持仓监控_{mode_tag}_{today}.xlsx"

    columns = config['excel']['columns']
    targets = config['allocation_targets']

    value_col = columns['market_value']
    pnl_col = columns['pnl_pct']
    ratio_col = columns['position_ratio']
    asset_col = columns['asset_class']
    drawdown_col = columns.get('drawdown_pct')

    total_value = safe_excel_value(df[value_col].sum())
    red_count = len([a for a in alerts if a.level == 'red'])
    yellow_count = len([a for a in alerts if a.level == 'yellow'])

    red_codes = set(str(a.code).strip() for a in alerts if a.level == 'red' and a.code)
    yellow_codes = set(str(a.code).strip() for a in alerts if a.level == 'yellow' and a.code)

    with pd.ExcelWriter(str(output_path), engine='xlsxwriter') as writer:
        workbook = writer.book

        fmt_header = workbook.add_format({
            'bold': True, 'bg_color': '#4472C4', 'font_color': 'white',
            'border': 1, 'align': 'center'
        })
        fmt_red = workbook.add_format({'bg_color': '#FFC7CE', 'font_color': '#9C0006'})
        fmt_yellow = workbook.add_format({'bg_color': '#FFEB9C', 'font_color': '#9C5700'})
        fmt_green = workbook.add_format({'bg_color': '#C6EFCE', 'font_color': '#006100'})
        fmt_money = workbook.add_format({'num_format': '#,##0.00', 'align': 'right'})
        fmt_pct = workbook.add_format({'num_format': '0.00%', 'align': 'right'})
        fmt_title = workbook.add_format({'bold': True, 'font_size': 14})
        fmt_subtitle = workbook.add_format({'bold': True, 'bg_color': '#D9E2F3'})

        fmt_row_red = workbook.add_format({'bg_color': '#FFC7CE'})
        fmt_row_red_pct = workbook.add_format({'bg_color': '#FFC7CE', 'num_format': '0.00%', 'align': 'right'})
        fmt_row_red_money = workbook.add_format({'bg_color': '#FFC7CE', 'num_format': '#,##0.00', 'align': 'right'})

        fmt_row_yellow = workbook.add_format({'bg_color': '#FFEB9C'})
        fmt_row_yellow_pct = workbook.add_format({'bg_color': '#FFEB9C', 'num_format': '0.00%', 'align': 'right'})
        fmt_row_yellow_money = workbook.add_format({'bg_color': '#FFEB9C', 'num_format': '#,##0.00', 'align': 'right'})

        # === Sheet1: 总览 ===
        ws1 = workbook.add_worksheet('总览面板')
        writer.sheets['总览面板'] = ws1

        ws1.write(0, 0, f"持仓监控 [{mode_tag}] {datetime.now().strftime('%Y-%m-%d %H:%M')}", fmt_title)

        ws1.write(2, 0, "总资产（元）", fmt_subtitle)
        write_safe(ws1, 2, 1, total_value, fmt_money)

        ws1.write(3, 0, "持仓数量", fmt_subtitle)
        write_safe(ws1, 3, 1, len(df))

        ws1.write(4, 0, "红灯预警", fmt_subtitle)
        ws1.write(4, 1, f"{red_count} 条", fmt_red if red_count > 0 else None)

        ws1.write(5, 0, "黄灯预警", fmt_subtitle)
        ws1.write(5, 1, f"{yellow_count} 条", fmt_yellow if yellow_count > 0 else None)

        if quick_mode:
            ws1.write(7, 0, "⚡ 快速模式：场外基金未更新，用上次数据", fmt_yellow)

        # === 资产配置 ===
        row_s = 9
        ws1.write(row_s, 0, "资产配置", fmt_title)
        for i, h in enumerate(["资产大类", "市值", "当前比例", "目标比例", "偏离"]):
            ws1.write(row_s + 1, i, h, fmt_header)

        for i, (_, arow) in enumerate(allocation_df.iterrows()):
            r = row_s + 2 + i
            asset_name = arow[asset_col]
            target = targets.get(asset_name, 0)

            current_ratio = safe_excel_value(arow.get('当前比例'))
            deviation = None
            if current_ratio is not None:
                deviation = current_ratio - target

            ws1.write(r, 0, asset_name)
            write_safe(ws1, r, 1, arow.get(value_col), fmt_money)
            write_safe(ws1, r, 2, current_ratio, fmt_pct)
            write_safe(ws1, r, 3, target, fmt_pct)

            if deviation is None:
                dev_fmt = fmt_green
            else:
                dev_fmt = fmt_red if abs(deviation) > 0.05 else (fmt_yellow if abs(deviation) > 0.03 else fmt_green)

            write_safe(ws1, r, 4, deviation, dev_fmt)

        # === Top5浮亏 ===
        t5_start = row_s + 2 + len(allocation_df) + 2
        ws1.write(t5_start, 0, "Top5 浮亏", fmt_title)

        for i, h in enumerate(["名称", "代码", "浮亏%", "回撤%", "仓位%", "市值"]):
            ws1.write(t5_start + 1, i, h, fmt_header)

        top5 = df[df[pnl_col].notna() & (df[pnl_col] < 0)].nsmallest(5, pnl_col)

        for i, (_, trow) in enumerate(top5.iterrows()):
            r = t5_start + 2 + i
            ws1.write(r, 0, str(trow.get(columns['name'], '')))
            ws1.write(r, 1, str(trow.get(columns['code'], '')))

            write_safe(ws1, r, 2, trow.get(pnl_col), fmt_pct)

            dd_val = trow.get(drawdown_col) if drawdown_col and drawdown_col in df.columns else None
            write_safe(ws1, r, 3, dd_val, fmt_pct)

            write_safe(ws1, r, 4, trow.get(ratio_col), fmt_pct)
            write_safe(ws1, r, 5, trow.get(value_col), fmt_money)

        ws1.set_column(0, 0, 18)
        ws1.set_column(1, 5, 14)

        # === Sheet2: 持仓明细 ===
        display_cols = [
            columns['code'], columns['name'], columns['asset_class'],
            columns['quantity'], columns['cost_price'], columns['latest_price'],
            columns['market_value'], columns['position_ratio'], columns['pnl_pct'],
        ]

        if drawdown_col and drawdown_col in df.columns:
            display_cols.append(drawdown_col)

        display_cols.extend([columns['channel'], columns['status']])
        display_cols = [c for c in display_cols if c in df.columns]

        df = df.copy()
        df['_原始顺序'] = range(len(df))

        display_df = df[display_cols + ['_原始顺序']].copy()

        type_order = df[columns['asset_class']].drop_duplicates().tolist()
        type_map = {t: i for i, t in enumerate(type_order)}

        display_df['_类型序'] = display_df[columns['asset_class']].map(type_map)
        display_df = display_df.sort_values(['_类型序', '_原始顺序'])
        display_df = display_df.drop(columns=['_原始顺序', '_类型序'])

        display_df = display_df.replace([np.inf, -np.inf], np.nan)

        display_df.to_excel(writer, sheet_name='持仓明细', index=False, startrow=1)

        ws2 = writer.sheets['持仓明细']
        ws2.write(0, 0, f"持仓明细 共{len(display_df)}只 | 🔴红={red_count} 🟡黄={yellow_count}", fmt_title)

        for i, c in enumerate(display_cols):
            ws2.write(1, i, c, fmt_header)

        for row_idx, (_, drow) in enumerate(display_df.iterrows()):
            code = str(drow.get(columns['code'], '')).strip()

            if code in red_codes:
                row_fmt = fmt_row_red
                row_fmt_pct = fmt_row_red_pct
                row_fmt_money = fmt_row_red_money
            elif code in yellow_codes:
                row_fmt = fmt_row_yellow
                row_fmt_pct = fmt_row_yellow_pct
                row_fmt_money = fmt_row_yellow_money
            else:
                continue

            excel_row = row_idx + 2

            for col_idx, col_name in enumerate(display_cols):
                val = safe_excel_value(drow.get(col_name))

                if col_name in [columns['market_value']]:
                    write_safe(ws2, excel_row, col_idx, val, row_fmt_money)
                elif col_name in [columns['position_ratio'], columns['pnl_pct']] or col_name == drawdown_col:
                    write_safe(ws2, excel_row, col_idx, val, row_fmt_pct)
                elif isinstance(val, (int, float, np.integer, np.floating)):
                    write_safe(ws2, excel_row, col_idx, val, row_fmt)
                else:
                    write_safe(ws2, excel_row, col_idx, val, row_fmt)

        ws2.set_column(0, 0, 10)
        ws2.set_column(1, 1, 18)
        ws2.set_column(2, max(len(display_cols) - 1, 2), 12)

        # === Sheet3: 预警详情 ===
        ws3 = workbook.add_worksheet('预警详情')
        writer.sheets['预警详情'] = ws3

        ws3.write(0, 0, f"预警详情 {red_count}红 {yellow_count}黄", fmt_title)

        for i, h in enumerate(["级别", "类别", "详情", "代码"]):
            ws3.write(1, i, h, fmt_header)

        if alerts:
            for i, alert in enumerate(alerts):
                r = 2 + i
                lvl_fmt = fmt_red if alert.level == "red" else fmt_yellow
                ws3.write(r, 0, "🔴红灯" if alert.level == "red" else "🟡黄灯", lvl_fmt)
                ws3.write(r, 1, str(alert.category))
                ws3.write(r, 2, str(alert.message))
                ws3.write(r, 3, str(alert.code) if alert.code else "")
        else:
            ws3.write(2, 0, "✅ 无预警，一切正常", fmt_green)

        ws3.set_column(0, 0, 8)
        ws3.set_column(1, 1, 10)
        ws3.set_column(2, 2, 55)
        ws3.set_column(3, 3, 12)

    logger.info(f"报告生成: {output_path}")
    return str(output_path)