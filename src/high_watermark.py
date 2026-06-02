"""
历史最高价（高水位）管理
- 记录每只持仓的历史最高价格
- 用于计算单只回撤%
"""
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

HWM_FILE = Path("data/high_watermark.json")


def load_high_watermark() -> dict:
    """加载历史最高价记录"""
    if HWM_FILE.exists():
        try:
            with open(HWM_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"加载高水位文件失败: {e}")
    return {}


def save_high_watermark(hwm: dict):
    """保存历史最高价记录"""
    HWM_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HWM_FILE, 'w', encoding='utf-8') as f:
        json.dump(hwm, f, ensure_ascii=False, indent=2)
    logger.info(f"高水位记录已保存: {len(hwm)} 条 → {HWM_FILE}")


def update_high_watermark(prices: dict, cash_codes: list = None, cost_prices: dict = None) -> dict:
    """
    用最新价格更新高水位，返回更新后的完整记录
    prices: {代码: 最新价格}
    cost_prices: {代码: 成本价}，首次初始化时用 max(当前价, 成本价)
    """
    cash_codes = cash_codes or []
    cost_prices = cost_prices or {}
    hwm = load_high_watermark()
    updated_count = 0

    for code, price in prices.items():
        if code in cash_codes:
            continue
        if price is None:
            continue
        try:
            price = float(price)
        except (ValueError, TypeError):
            continue

        if code in hwm:
            # 已有记录，只在创新高时更新
            if price > hwm[code]:
                hwm[code] = price
                updated_count += 1
        else:
            # 首次记录：用 max(当前价, 成本价) 作为初始高水位
            cost = cost_prices.get(code, 0)
            try:
                cost = float(cost) if cost else 0
            except (ValueError, TypeError):
                cost = 0
            hwm[code] = max(price, cost)
            updated_count += 1

    save_high_watermark(hwm)
    logger.info(f"高水位更新: {updated_count} 只创新高或首次记录")
    return hwm