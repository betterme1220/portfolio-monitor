"""
回写最新价格、市值、仓位比例、浮动盈亏%、单只回撤% 到原始 portfolio.xlsx
"""
import math
import shutil
import openpyxl
import pandas as pd
from pathlib import Path
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


def writeback_to_portfolio(file_path: str, sheet_name: str, df: pd.DataFrame, columns: dict):
    """把最新数据回写到原始Excel（保留所有格式）"""
    # === 备份 ===
    backup_dir = Path(file_path).parent / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / f"portfolio_backup_{datetime.now():%Y%m%d_%H%M}.xlsx"
    try:
        shutil.copy2(file_path, backup_path)
        logger.info(f"✅ 已备份原始文件 → {backup_path}")
    except Exception as e:
        logger.warning(f"备份失败: {e}")

    # === 列名配置 ===
    code_col = columns['code']
    price_col = columns.get('latest_price')
    value_col = columns.get('market_value')
    ratio_col = columns.get('position_ratio')
    pnl_col = columns.get('pnl_pct')
    drawdown_col = columns.get('drawdown_pct')

    # === 打开Excel ===
    wb = openpyxl.load_workbook(file_path, keep_vba=False)
    ws = wb[sheet_name]

    # === 1. 建立表头映射 ===
    header_map = {}
    for col_idx in range(1, ws.max_column + 1):
        cell_value = ws.cell(row=1, column=col_idx).value
        if cell_value:
            header_map[str(cell_value).strip()] = col_idx

    logger.info(f"Excel表头映射: {list(header_map.keys())[:12]}")

    code_col_idx = header_map.get(code_col)
    price_col_idx = header_map.get(price_col) if price_col else None
    value_col_idx = header_map.get(value_col) if value_col else None
    ratio_col_idx = header_map.get(ratio_col) if ratio_col else None
    pnl_col_idx = header_map.get(pnl_col) if pnl_col else None
    drawdown_col_idx = header_map.get(drawdown_col) if drawdown_col else None

    logger.info(f"列匹配 → 代码:{code_col_idx} | 价格:{price_col_idx} | "
                f"市值:{value_col_idx} | 仓位:{ratio_col_idx} | "
                f"盈亏%:{pnl_col_idx} | 回撤%:{drawdown_col_idx}")

    if not code_col_idx:
        logger.error(f"❌ 找不到代码列 '{code_col}'，回写失败")
        wb.close()
        return False

    # === 2. 建立代码 → 数据映射 ===
    data_map = {}
    for _, row in df.iterrows():
        code = str(row[code_col]).strip()
        if not code or code.lower() in ('nan', 'none', ''):
            continue

        def safe_val(col_name):
            if col_name and col_name in df.columns:
                v = row[col_name]
                if v is None:
                    return None
                if isinstance(v, float) and math.isnan(v):
                    return None
                return v
            return None

        data_map[code] = {
            'price': safe_val(price_col),
            'value': safe_val(value_col),
            'ratio': safe_val(ratio_col),
            'pnl': safe_val(pnl_col),
            'drawdown': safe_val(drawdown_col),
        }

    logger.info(f"DataFrame数据映射: {len(data_map)} 条")
    sample_codes = list(data_map.keys())[:3]
    for c in sample_codes:
        logger.info(f"  样本 {c}: {data_map[c]}")

    # === 3. 逐行回写 ===
    updated_count = 0
    for row_idx in range(2, ws.max_row + 1):
        cell_code = ws.cell(row=row_idx, column=code_col_idx).value
        if not cell_code:
            continue

        # 统一转字符串，处理Excel数字格式
        if isinstance(cell_code, (int, float)):
            code = str(int(cell_code)).strip()
        else:
            code = str(cell_code).strip()

        # 左补零（6位股票代码）
        if code.isdigit() and len(code) < 6:
            code = code.zfill(6)

        if code not in data_map:
            continue

        d = data_map[code]
        updated = False

        # 写入最新价格
        if price_col_idx and d['price'] is not None:
            ws.cell(row=row_idx, column=price_col_idx).value = float(d['price'])
            updated = True

        # 写入持仓市值
        if value_col_idx and d['value'] is not None:
            ws.cell(row=row_idx, column=value_col_idx).value = float(d['value'])
            ws.cell(row=row_idx, column=value_col_idx).number_format = '#,##0.00'
            updated = True

        # 写入仓位比例
        if ratio_col_idx and d['ratio'] is not None:
            ws.cell(row=row_idx, column=ratio_col_idx).value = float(d['ratio'])
            ws.cell(row=row_idx, column=ratio_col_idx).number_format = '0.00%'
            updated = True

        # 写入浮动盈亏%
        if pnl_col_idx and d['pnl'] is not None:
            ws.cell(row=row_idx, column=pnl_col_idx).value = float(d['pnl'])
            ws.cell(row=row_idx, column=pnl_col_idx).number_format = '0.00%'
            updated = True

        # 写入单只回撤%
        if drawdown_col_idx and d['drawdown'] is not None:
            ws.cell(row=row_idx, column=drawdown_col_idx).value = float(d['drawdown'])
            ws.cell(row=row_idx, column=drawdown_col_idx).number_format = '0.00%'
            updated = True

        if updated:
            updated_count += 1

    # === 4. 保存 ===
    try:
        wb.save(file_path)
        logger.info(f"✅ 回写完成！共更新 {updated_count} 条记录 → {file_path}")
        return True
    except PermissionError:
        logger.error(f"❌ 无法保存 {file_path}，请关闭 Excel/WPS 后重试")
        logger.error(f"   数据已备份在: {backup_path}")
        return False
    finally:
        wb.close()