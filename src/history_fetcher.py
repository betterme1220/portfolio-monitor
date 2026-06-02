"""
历史行情拉取与本地缓存
- 只针对场内ETF和股票
- 第一次运行：拉取250天历史数据
- 之后每天运行：只追加当天新数据
- 数据源优先级：baostock → 腾讯日K线 → 东方财富网页 → AKShare
"""
import baostock as bs
import pandas as pd
import requests
import logging
import time
import random
from pathlib import Path
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

HISTORY_DIR = Path("data/history")

# baostock 登录状态
_bs_logged_in = False


def _bs_login():
    """baostock 登录（整个运行周期只登录一次）"""
    global _bs_logged_in
    if not _bs_logged_in:
        lg = bs.login()
        if lg.error_code == '0':
            _bs_logged_in = True
            logger.debug("baostock 登录成功")
        else:
            logger.warning(f"baostock 登录失败: {lg.error_msg}")


def _bs_logout():
    """baostock 登出"""
    global _bs_logged_in
    if _bs_logged_in:
        bs.logout()
        _bs_logged_in = False


def get_cache_path(code: str) -> Path:
    """获取本地缓存文件路径"""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return HISTORY_DIR / f"{code}.csv"


def load_local_history(code: str) -> pd.DataFrame:
    """读取本地已有的历史数据"""
    cache_path = get_cache_path(code)
    if not cache_path.exists():
        return pd.DataFrame(columns=['date', 'close'])

    try:
        df = pd.read_csv(cache_path)
        df['date'] = pd.to_datetime(df['date'])
        # 转换数值列
        num_cols = ['open', 'high', 'low', 'close', 'volume', 'turn']
        for col in num_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.drop_duplicates(subset=['date']).sort_values('date').reset_index(drop=True)
        return df
    except Exception as e:
        logger.warning(f"读取本地历史失败 {code}: {e}")
        return pd.DataFrame(columns=['date', 'close'])


def fetch_and_update_history(code: str, fetch_days: int = 250) -> pd.DataFrame:
    """
    拉取历史行情并与本地缓存合并
    - 本地没有 → 拉取最近250天
    - 本地有 → 只追加新数据
    """
    local_df = load_local_history(code)
    cache_path = get_cache_path(code)

    if local_df.empty:
        # 首次：多拉一些天数确保有250个交易日
        start_date = (datetime.now() - timedelta(days=fetch_days * 2)).strftime('%Y-%m-%d')
        end_date = datetime.now().strftime('%Y-%m-%d')
        is_first = True
    else:
        last_date = local_df['date'].max()
        start_date = (last_date + timedelta(days=1)).strftime('%Y-%m-%d')
        end_date = datetime.now().strftime('%Y-%m-%d')
        is_first = False

        if start_date > end_date:
            return local_df

    # 多源拉取
    new_df = _fetch_multi_source(code, start_date, end_date)

    # 首次运行只保留最近250天
    if is_first and not new_df.empty and len(new_df) > fetch_days:
        new_df = new_df.tail(fetch_days).reset_index(drop=True)

    if new_df.empty and local_df.empty:
        logger.warning(f"  {code} 全部数据源失败且无本地缓存")
        return pd.DataFrame(columns=['date', 'close'])

    if new_df.empty:
        return local_df

    # 合并去重保存
    if local_df.empty:
        combined = new_df.copy()
    else:
        combined = pd.concat([local_df, new_df], ignore_index=True)
    combined['date'] = pd.to_datetime(combined['date'])
    combined = combined.drop_duplicates(subset=['date']).sort_values('date').reset_index(drop=True)
    combined.to_csv(cache_path, index=False)

    new_count = len(combined) - len(local_df)
    if new_count > 0:
        logger.debug(f"  {code} +{new_count}条，共{len(combined)}条")

    return combined


def _fetch_multi_source(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    多数据源拉取，按优先级：
    1. baostock（最稳定，免费不限频）
    2. 腾讯日K线（实测兜底效果好）
    3. 东方财富网页接口
    4. AKShare（容易断连，放最后）
    """
    # 源1：baostock
    df = _try_baostock(code, start_date, end_date)
    if not df.empty:
        return df

    time.sleep(0.5)

    # 源2：腾讯日K线
    df = _try_tencent_kline(code, start_date, end_date)
    if not df.empty:
        return df

    time.sleep(0.5)

    # 源3：东方财富网页
    df = _try_eastmoney_kline(code, start_date, end_date)
    if not df.empty:
        return df

    time.sleep(0.5)

    # 源4：AKShare（最后兜底）
    df = _try_akshare(code, start_date, end_date)
    if not df.empty:
        return df

    return pd.DataFrame(columns=['date', 'close'])


def _get_baostock_code(code: str) -> str:
    """纯数字代码 → baostock格式"""
    if code.startswith('6') or code.startswith('5'):
        return f"sh.{code}"
    else:
        return f"sz.{code}"


def _try_baostock(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    baostock 日K线（最稳定的数据源）
    - 免费、不限频率、不会被断连
    - adjustflag: 2=前复权
    """
    _bs_login()

    bs_code = _get_baostock_code(code)

    for attempt in range(2):
        try:
            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,open,high,low,close,volume,turn",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="2"  # 前复权
            )

            if rs.error_code != '0':
                logger.debug(f"  {code} baostock错误: {rs.error_msg}")
                if attempt < 1:
                    time.sleep(1)
                continue

            df = rs.get_data()

            if df.empty or len(df) == 0:
                return pd.DataFrame(columns=['date', 'close'])

            df['date'] = pd.to_datetime(df['date'])
            df['close'] = pd.to_numeric(df['close'], errors='coerce')
            df = df.dropna(subset=['close'])
            df = df[df['close'] > 0]

            if not df.empty:
                logger.debug(f"  {code} baostock成功 {len(df)}条")
                # 转换数值列
                num_cols = ['open', 'high', 'low', 'close', 'volume', 'turn']
                for col in num_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                return df.sort_values('date').reset_index(drop=True)

        except Exception as e:
            logger.debug(f"  {code} baostock异常: {e}")
            if attempt < 1:
                time.sleep(1)

    return pd.DataFrame(columns=['date', 'close'])


def _get_tencent_prefix(code: str) -> str:
    """根据代码判断腾讯前缀"""
    if code.startswith('6') or code.startswith('5'):
        return 'sh'
    return 'sz'


def _try_tencent_kline(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    腾讯财经日K线接口
    实测兜底效果好，作为第二优先
    """
    try:
        prefix = _get_tencent_prefix(code)
        tc_code = f"{prefix}{code}"

        # 确保日期格式是 yyyy-mm-dd
        s_date = start_date if '-' in start_date else f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}"
        e_date = end_date if '-' in end_date else f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"

        start_dt = datetime.strptime(s_date, '%Y-%m-%d')
        end_dt = datetime.strptime(e_date, '%Y-%m-%d')
        days_needed = (end_dt - start_dt).days + 50

        url = (
            f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
            f"?param={tc_code},day,{s_date},{e_date},{days_needed},qfq"
        )

        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Referer': 'https://web.ifzq.gtimg.cn/'
        }

        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code != 200:
            return pd.DataFrame(columns=['date', 'close'])

        data = resp.json()
        stock_data = data.get('data', {}).get(tc_code, {})

        # 尝试多个key
        kline = None
        for key in ['qfqday', 'day', 'priceday']:
            if key in stock_data and stock_data[key]:
                kline = stock_data[key]
                break

        if not kline:
            return pd.DataFrame(columns=['date', 'close'])

        # 解析：[日期, 开, 收, 高, 低, 量]
        records = []
        for item in kline:
            if len(item) >= 3:
                records.append({
                    'date': item[0],
                    'close': float(item[2])
                })

        if not records:
            return pd.DataFrame(columns=['date', 'close'])

        df = pd.DataFrame(records)
        df['date'] = pd.to_datetime(df['date'])

        # 过滤日期范围
        start_filter = pd.to_datetime(s_date)
        end_filter = pd.to_datetime(e_date)
        df = df[(df['date'] >= start_filter) & (df['date'] <= end_filter)]

        if not df.empty:
            logger.debug(f"  {code} 腾讯成功 {len(df)}条")

        return df.sort_values('date').reset_index(drop=True)

    except Exception as e:
        logger.debug(f"  {code} 腾讯失败: {e}")
        return pd.DataFrame(columns=['date', 'close'])


def _try_eastmoney_kline(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    东方财富网页K线接口
    直接调HTTP，不经过AKShare封装
    """
    try:
        if code.startswith('6') or code.startswith('5'):
            secid = f"1.{code}"
        else:
            secid = f"0.{code}"

        # 日期转为纯数字格式
        s_date = start_date.replace('-', '')
        e_date = end_date.replace('-', '')

        start_dt = datetime.strptime(s_date, '%Y%m%d')
        end_dt = datetime.strptime(e_date, '%Y%m%d')
        days_needed = (end_dt - start_dt).days + 30

        url = (
            f"https://push2his.eastmoney.com/api/qt/stock/kline/get"
            f"?secid={secid}"
            f"&fields1=f1,f2,f3,f4,f5,f6"
            f"&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
            f"&klt=101"
            f"&fqt=1"
            f"&beg={s_date}"
            f"&end={e_date}"
            f"&lmt={days_needed}"
        )

        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Referer': 'https://quote.eastmoney.com/'
        }

        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code != 200:
            return pd.DataFrame(columns=['date', 'close'])

        data = resp.json()
        klines = data.get('data', {})
        if not klines:
            return pd.DataFrame(columns=['date', 'close'])
        klines = klines.get('klines', [])

        if not klines:
            return pd.DataFrame(columns=['date', 'close'])

        # 解析："日期,开,收,高,低,量,额,振幅,涨跌幅,涨跌额,换手率"
        records = []
        for line in klines:
            parts = line.split(',')
            if len(parts) >= 3:
                records.append({
                    'date': parts[0],
                    'close': float(parts[2])
                })

        if not records:
            return pd.DataFrame(columns=['date', 'close'])

        df = pd.DataFrame(records)
        df['date'] = pd.to_datetime(df['date'])

        if not df.empty:
            logger.debug(f"  {code} 东财网页成功 {len(df)}条")

        return df.sort_values('date').reset_index(drop=True)

    except Exception as e:
        logger.debug(f"  {code} 东财网页失败: {e}")
        return pd.DataFrame(columns=['date', 'close'])


def _try_akshare(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """AKShare（最后兜底，容易断连）"""
    import akshare as ak

    s_date = start_date.replace('-', '')
    e_date = end_date.replace('-', '')

    # 先试ETF
    try:
        df = ak.fund_etf_hist_em(
            symbol=code, period="daily",
            start_date=s_date, end_date=e_date, adjust="qfq"
        )
        if not df.empty:
            df = df.rename(columns={'日期': 'date', '收盘': 'close'})
            df = df[['date', 'close']].copy()
            df['date'] = pd.to_datetime(df['date'])
            return df.sort_values('date').reset_index(drop=True)
    except Exception:
        pass

    # 再试股票
    try:
        df = ak.stock_zh_a_hist(
            symbol=code, period="daily",
            start_date=s_date, end_date=e_date, adjust="qfq"
        )
        if not df.empty:
            df = df.rename(columns={'日期': 'date', '收盘': 'close'})
            df = df[['date', 'close']].copy()
            df['date'] = pd.to_datetime(df['date'])
            return df.sort_values('date').reset_index(drop=True)
    except Exception:
        pass

    return pd.DataFrame(columns=['date', 'close'])


def fetch_history_for_portfolio(portfolio_df, columns, cash_codes, signal_config):
    """
    为持仓表中所有场内品种拉取/更新历史数据
    返回 {代码: DataFrame[date, close]}
    """
    history_data = {}
    code_col = columns['code']
    channel_col = columns['channel']
    type_col = columns['type']

    fetch_days = signal_config.get('history', {}).get('fetch_days', 250)
    exclude_types = signal_config.get('exclude_types', [])
    include_channels = signal_config.get('include_channels', ['场内'])

    # 筛选场内品种
    codes_to_fetch = []
    for _, row in portfolio_df.iterrows():
        code = str(row[code_col]).strip()
        if not code or code == 'nan' or code in cash_codes:
            continue
        if len(code) != 6 or not code.isdigit():
            continue

        channel = str(row.get(channel_col, '')).strip()
        if channel not in include_channels:
            continue

        asset_type = str(row.get(type_col, '')).strip()
        if asset_type in exclude_types:
            continue

        codes_to_fetch.append(code)

    codes_to_fetch = list(set(codes_to_fetch))
    logger.info(f"[历史行情] 需处理 {len(codes_to_fetch)} 只场内品种")

    # 登录baostock
    _bs_login()

    # 逐只拉取
    for i, code in enumerate(codes_to_fetch):
        df = fetch_and_update_history(code, fetch_days)
        if not df.empty:
            history_data[code] = df

        if (i + 1) % 10 == 0:
            logger.info(f"  历史行情进度: {i+1}/{len(codes_to_fetch)}，成功 {len(history_data)} 只")

        # 随机间隔
        time.sleep(random.uniform(0.3, 0.8))

    # 登出baostock
    _bs_logout()

    logger.info(f"[历史行情] 完成，成功 {len(history_data)}/{len(codes_to_fetch)} 只")
    return history_data