import pandas as pd
import logging

logger = logging.getLogger(__name__)


def load_portfolio(file_path, sheet_name, columns):
    """读取持仓表，自动过滤空行"""
    logger.info(f"读取文件: {file_path}, Sheet: {sheet_name}")

    df = pd.read_excel(file_path, sheet_name=sheet_name)

    code_col = columns['code']

    # 代码列转字符串并清理
    df[code_col] = df[code_col].astype(str).str.strip()

    # 过滤空行
    df = df[~df[code_col].isin(['', 'nan', 'None', 'NaN', 'none'])]
    df = df.reset_index(drop=True)

    # 确保数值列是数字类型
    numeric_cols = [
        columns.get('quantity'),
        columns.get('cost_price'),
        columns.get('market_value'),
        columns.get('latest_price'),
    ]
    for col in numeric_cols:
        if col and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    logger.info(f"加载 {len(df)} 条活跃持仓")
    return df