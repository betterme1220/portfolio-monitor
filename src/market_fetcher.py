import akshare as ak
import pandas as pd
import requests
import time
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

NAV_CACHE_FILE = Path("data/last_nav.json")


# ============================================================
# 备用数据源：腾讯财经
# ============================================================
def fetch_tencent_batch(codes):
    """腾讯财经批量行情（最多一次50只）"""
    prices = {}
    tencent_codes = []
    for code in codes:
        code = str(code).strip()
        if code.startswith('6') or code.startswith('5'):
            tencent_codes.append(f"sh{code}")
        else:
            tencent_codes.append(f"sz{code}")

    batch_size = 50
    for i in range(0, len(tencent_codes), batch_size):
        batch = tencent_codes[i:i+batch_size]
        url = f"http://qt.gtimg.cn/q={','.join(batch)}"
        try:
            resp = requests.get(url, timeout=10)
            resp.encoding = 'gbk'
            for line in resp.text.strip().split('\n'):
                if '~' not in line:
                    continue
                parts = line.split('~')
                if len(parts) >= 4:
                    stock_code = parts[2]
                    current_price = parts[3]
                    try:
                        price = float(current_price)
                        if price > 0:
                            prices[stock_code] = price
                    except (ValueError, IndexError):
                        continue
        except Exception as e:
            logger.warning(f"腾讯行情批次失败: {e}")
            continue
        time.sleep(0.2)

    return prices


# ============================================================
# 备用数据源：新浪财经
# ============================================================
def fetch_sina_batch(codes):
    """新浪财经批量行情"""
    prices = {}
    sina_codes = []
    for code in codes:
        code = str(code).strip()
        if code.startswith('6') or code.startswith('5'):
            sina_codes.append(f"sh{code}")
        else:
            sina_codes.append(f"sz{code}")

    batch_size = 50
    for i in range(0, len(sina_codes), batch_size):
        batch = sina_codes[i:i+batch_size]
        url = f"http://hq.sinajs.cn/list={','.join(batch)}"
        headers = {'Referer': 'http://finance.sina.com.cn'}
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            resp.encoding = 'gbk'
            for line in resp.text.strip().split('\n'):
                if 'hq_str_' not in line or '="";' in line:
                    continue
                code_part = line.split('hq_str_')[1].split('=')[0]
                raw_code = code_part[2:]
                data_part = line.split('"')[1]
                fields = data_part.split(',')
                if len(fields) >= 4:
                    try:
                        price = float(fields[3])
                        if price > 0:
                            prices[raw_code] = price
                    except (ValueError, IndexError):
                        continue
        except Exception as e:
            logger.warning(f"新浪行情批次失败: {e}")
            continue
        time.sleep(0.2)

    return prices


# ============================================================
# 主数据源：AKShare
# ============================================================
def fetch_akshare_stock():
    """AKShare拉取A股行情"""
    try:
        df = ak.stock_zh_a_spot_em()
        logger.info(f"[AKShare] 股票行情成功，共 {len(df)} 只")
        return df
    except Exception as e:
        logger.warning(f"[AKShare] 股票行情失败: {e}")
        return pd.DataFrame()


def fetch_akshare_etf():
    """AKShare拉取ETF行情"""
    try:
        df = ak.fund_etf_spot_em()
        logger.info(f"[AKShare] ETF行情成功，共 {len(df)} 只")
        return df
    except Exception as e:
        logger.warning(f"[AKShare] ETF行情失败: {e}")
        return pd.DataFrame()


# ============================================================
# 场外基金净值
# ============================================================
def fetch_fund_nav(code, retry_times=2, retry_delay=3):
    """拉取单只场外基金最新净值"""
    for attempt in range(retry_times):
        try:
            df = ak.fund_open_fund_info_em(symbol=code, indicator="单位净值走势")
            if not df.empty:
                return float(df.iloc[-1]['单位净值'])
        except Exception as e:
            if attempt < retry_times - 1:
                time.sleep(retry_delay)
            else:
                logger.debug(f"基金 {code} 净值拉取失败: {e}")
    return None


# ============================================================
# 净值缓存
# ============================================================
def _load_last_nav() -> dict:
    """读取上次保存的场外基金净值"""
    if NAV_CACHE_FILE.exists():
        try:
            with open(NAV_CACHE_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_nav_cache(prices: dict, fund_codes: list):
    """保存场外基金净值到缓存文件"""
    nav_data = {}
    for code in fund_codes:
        if code in prices:
            nav_data[code] = prices[code]

    if nav_data:
        NAV_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(NAV_CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(nav_data, f, ensure_ascii=False, indent=2)
        logger.info(f"[净值缓存] 保存 {len(nav_data)} 只 → {NAV_CACHE_FILE}")


# ============================================================
# 主入口
# ============================================================
def fetch_all_prices(portfolio_df, columns, cash_codes, data_config, quick_mode=False):
    """多数据源行情拉取"""
    prices = {}
    code_col = columns['code']
    channel_col = columns['channel']
    retry_times = data_config.get('retry_times', 2)
    retry_delay = data_config.get('retry_delay', 3)

    all_codes = []
    fund_codes = []

    for _, row in portfolio_df.iterrows():
        code = str(row[code_col]).strip()
        if not code or code == 'nan' or code == 'None':
            continue
        if len(code) != 6 or not code.isdigit():
            continue
        if code in cash_codes:
            continue

        channel = str(row.get(channel_col, '')).strip()
        if channel == '场外':
            fund_codes.append(code)
        else:
            all_codes.append(code)

    all_codes = list(set(all_codes))
    fund_codes = list(set(fund_codes))

    logger.info(f"需要拉取: 场内 {len(all_codes)} 只, 场外基金 {len(fund_codes)} 只")

    # ========== 场内行情 ==========
    logger.info("=" * 40)
    logger.info(">>> 数据源1: AKShare（东方财富）")

    stock_df = fetch_akshare_stock()
    etf_df = fetch_akshare_etf()

    matched_ak = 0
    unmatched_codes = []

    for code in all_codes:
        found = False
        if not stock_df.empty:
            match = stock_df[stock_df['代码'] == code]
            if not match.empty:
                prices[code] = float(match.iloc[0]['最新价'])
                matched_ak += 1
                found = True
        if not found and not etf_df.empty:
            match = etf_df[etf_df['代码'] == code]
            if not match.empty:
                prices[code] = float(match.iloc[0]['最新价'])
                matched_ak += 1
                found = True
        if not found:
            unmatched_codes.append(code)

    logger.info(f"[AKShare] 匹配 {matched_ak} 只")

    if unmatched_codes:
        logger.info(f">>> 数据源2: 腾讯财经（{len(unmatched_codes)} 只未匹配）")
        tencent_prices = fetch_tencent_batch(unmatched_codes)
        matched_tx = 0
        still_unmatched = []
        for code in unmatched_codes:
            if code in tencent_prices:
                prices[code] = tencent_prices[code]
                matched_tx += 1
            else:
                still_unmatched.append(code)
        logger.info(f"[腾讯] 匹配 {matched_tx} 只")

        if still_unmatched:
            logger.info(f">>> 数据源3: 新浪财经（{len(still_unmatched)} 只未匹配）")
            sina_prices = fetch_sina_batch(still_unmatched)
            matched_sina = 0
            final_unmatched = []
            for code in still_unmatched:
                if code in sina_prices:
                    prices[code] = sina_prices[code]
                    matched_sina += 1
                else:
                    final_unmatched.append(code)
            logger.info(f"[新浪] 匹配 {matched_sina} 只")
            if final_unmatched:
                logger.warning(f"最终未匹配: {final_unmatched}")

    # ========== 场外基金 ==========
    if not quick_mode and fund_codes:
        logger.info(f">>> 场外基金净值拉取（{len(fund_codes)} 只）")
        matched_fund = 0
        failed_funds = []
        for i, code in enumerate(fund_codes):
            nav = fetch_fund_nav(code, retry_times, retry_delay)
            if nav is not None:
                prices[code] = nav
                matched_fund += 1
            else:
                failed_funds.append(code)
            if (i + 1) % 10 == 0:
                logger.info(f"  基金进度: {i+1}/{len(fund_codes)}")
            time.sleep(0.3)
        logger.info(f"[场外基金] 成功 {matched_fund} 只，失败 {len(failed_funds)} 只")
        if failed_funds:
            logger.warning(f"失败基金: {failed_funds[:20]}")
        save_nav_cache(prices, fund_codes)
    elif quick_mode and fund_codes:
        logger.info(f"快速模式：用上次净值填充 {len(fund_codes)} 只场外基金")
        last_nav = _load_last_nav()
        filled = 0
        for code in fund_codes:
            if code in last_nav:
                prices[code] = last_nav[code]
                filled += 1
        logger.info(f"  填充成功 {filled} 只（来自上次记录）")

    logger.info("=" * 40)
    logger.info(f"最终结果: 共获取 {len(prices)} 只行情")
    return prices