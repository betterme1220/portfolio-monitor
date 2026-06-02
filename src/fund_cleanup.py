"""
基金清理与调仓决策模块 v2
- 自动读取 data/fund_metadata.xlsx 补充费率/规模/经理等信息
- 自动同步：持仓表新增基金自动追加到 metadata
- 6条警戒线 + 清理预警 + 交易前核验 + 诊断 + 聪明钱 + 评分 + 执行计划 + 执行记录
- 留15%现金
"""
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

METADATA_PATH = Path('data/fund_metadata.xlsx')


def _load_and_sync_metadata(df, columns):
    """
    读取 fund_metadata.xlsx，与持仓表同步：
    - 持仓表有但 metadata 没有的 → 自动追加（基础字段填入，扩展字段留空）
    - 持仓表没有但 metadata 有的 → 标记"已清仓"
    返回 merge 后的 DataFrame
    """
    code_col = columns['code']
    name_col = columns['name']
    type_col = columns['type']
    channel_col = columns['channel']

    # 持仓表所有代码（去除现金类）
    portfolio_codes = set()
    portfolio_info = {}
    for _, row in df.iterrows():
        code = str(row[code_col]).strip()
        if not code or code == 'nan':
            continue
        portfolio_codes.add(code)
        portfolio_info[code] = {
            '代码': code,
            '基金名称': str(row[name_col]).strip(),
            '类别': str(row.get(type_col, '')).strip(),
            '份额': str(row.get(channel_col, '')).strip(),
        }

    # 读取或创建 metadata
    if METADATA_PATH.exists():
        try:
            meta_df = pd.read_excel(str(METADATA_PATH), dtype={'代码': str})
            meta_df['代码'] = meta_df['代码'].astype(str).str.strip()
        except Exception as e:
            logger.warning(f"[metadata] 读取失败: {e}，将创建新文件")
            meta_df = pd.DataFrame()
    else:
        meta_df = pd.DataFrame()

    # metadata 已有代码
    if not meta_df.empty and '代码' in meta_df.columns:
        existing_codes = set(meta_df['代码'].tolist())
    else:
        existing_codes = set()
        meta_df = pd.DataFrame()

    # 找出新增的
    new_codes = portfolio_codes - existing_codes
    if new_codes:
        new_rows = []
        for code in sorted(new_codes):
            info = portfolio_info.get(code, {})
            new_rows.append({
                '代码': code,
                '基金名称': info.get('基金名称', ''),
                '类别': info.get('类别', ''),
                '份额': info.get('份额', ''),
                '基金经理': '',
                '管理费': '',
                '托管费': '',
                '销售服务费': '',
                '总费率': '',
                '基金规模(亿)': '',
                '经理变更': '',
                '近1年排名分位': '',
                '连续跑输季度': '',
                '累计跑输': '',
                '风格漂移': '',
                '建议动作': '',
                '替代代码': '',
                '替代名称': '',
                '底仓意见': '',
                '目标权重': '',
                '状态': '活跃',
            })

        new_df = pd.DataFrame(new_rows)
        meta_df = pd.concat([meta_df, new_df], ignore_index=True)
        logger.info(f"[metadata] 新增 {len(new_codes)} 只: {sorted(new_codes)}")

    # 标记已清仓的
    if not meta_df.empty and '代码' in meta_df.columns:
        cleared = existing_codes - portfolio_codes
        if cleared:
            mask = meta_df['代码'].isin(cleared)
            if '状态' not in meta_df.columns:
                meta_df['状态'] = '活跃'
            meta_df.loc[mask, '状态'] = '已清仓'
            logger.info(f"[metadata] 标记已清仓 {len(cleared)} 只")

        # 确保活跃标记
        active_mask = meta_df['代码'].isin(portfolio_codes)
        meta_df.loc[active_mask, '状态'] = '活跃'

    # 保存回文件
    try:
        METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        meta_df.to_excel(str(METADATA_PATH), index=False)
        logger.info(f"[metadata] 已保存: {len(meta_df)} 条 → {METADATA_PATH}")
    except Exception as e:
        logger.warning(f"[metadata] 保存失败: {e}")

    # Merge 到持仓 df
    if meta_df.empty:
        return df

    # 只取活跃的 metadata
    active_meta = meta_df[meta_df.get('状态', pd.Series(['活跃'] * len(meta_df))) == '活跃'].copy()

    # 避免列名冲突：metadata 中与持仓表重复的列用 metadata 的覆盖
    merge_cols = ['代码', '基金经理', '管理费', '托管费', '销售服务费', '总费率',
                  '基金规模(亿)', '经理变更', '近1年排名分位', '连续跑输季度',
                  '累计跑输', '风格漂移', '建议动作', '替代代码', '替代名称',
                  '底仓意见', '目标权重']
    available_cols = [c for c in merge_cols if c in active_meta.columns]
    merge_meta = active_meta[available_cols].copy()

    # 确保持仓 df 的代码列是字符串
    df[code_col] = df[code_col].astype(str).str.strip()

    merged = df.merge(merge_meta, left_on=code_col, right_on='代码', how='left', suffixes=('', '_meta'))

    # 清理重复的 '代码' 列
    if '代码_meta' in merged.columns:
        merged.drop(columns=['代码_meta'], inplace=True, errors='ignore')
    if '代码' in merged.columns and code_col != '代码':
        merged.drop(columns=['代码'], inplace=True, errors='ignore')

    return merged


def _parse_fee(val):
    """解析费率字段，支持 '1.20%' / '~1.40%' / 0.012 等格式"""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    val = str(val).strip()
    if not val or val in ('', 'nan', '待查', '—'):
        return None
    val = val.replace('~', '').replace('～', '').replace('%', '').strip()
    try:
        v = float(val)
        # 如果值>1说明是百分比形式（如 1.20 表示 1.20%）
        if v > 1:
            return v / 100
        return v
    except (ValueError, TypeError):
        return None


def _parse_number(val):
    """解析数字字段"""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    val = str(val).strip()
    if not val or val in ('', 'nan', '待查', '待计算', '—'):
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _check_alerts(df, columns, config):
    """Sheet1: 警戒线规则（6条）"""
    code_col = columns['code']
    name_col = columns['name']
    type_col = columns['type']
    market_value_col = columns.get('market_value', '持仓市值')

    total_value = df[market_value_col].sum()
    if total_value <= 0:
        total_value = 1

    alerts = []

    for _, row in df.iterrows():
        code = str(row[code_col]).strip()
        name = str(row[name_col]).strip()
        asset_type = str(row.get(type_col, '')).strip()
        market_value = row.get(market_value_col, 0)
        if pd.isna(market_value):
            market_value = 0
        current_weight = float(market_value) / total_value

        triggered = []

        # 1. 费用警戒：总费率 > 1.50%
        fee = _parse_fee(row.get('总费率', None))
        if fee is not None and fee > 0.015:
            triggered.append({
                '规则': '费用警戒',
                '触发条件': f'总费率{fee*100:.2f}%>1.50%',
                '处理动作': '替换或降权',
                '优先级': '高',
            })

        # 2. 主动经理警戒
        manager_change = str(row.get('经理变更', '')).strip()
        if manager_change and manager_change not in ('', 'nan', '无', '否', '待查'):
            triggered.append({
                '规则': '主动经理警戒',
                '触发条件': f'经理变更: {manager_change}',
                '处理动作': '暂停加仓，季度复盘',
                '优先级': '高',
            })

        # 3. 业绩警戒：连续跑输季度 >= 4
        underperform_q = _parse_number(row.get('连续跑输季度', None))
        if underperform_q is not None and underperform_q >= 4:
            triggered.append({
                '规则': '业绩警戒',
                '触发条件': f'连续{int(underperform_q)}季度跑输基准',
                '处理动作': '减半或替换',
                '优先级': '高',
            })

        # 指增跑输 > 3%
        cum_underperform = _parse_fee(row.get('累计跑输', None))
        if cum_underperform is not None and cum_underperform < -0.03:
            if '增强' in name or '指增' in name or '指数增强' in asset_type:
                triggered.append({
                    '规则': '业绩警戒',
                    '触发条件': f'指增累计跑输{cum_underperform*100:.1f}%>3%',
                    '处理动作': '减半或替换',
                    '优先级': '高',
                })

        # 4. 规模警戒：主动/主题基金规模 < 2亿（场外基金用更宽松标准）
        fund_size = _parse_number(row.get('基金规模(亿)', None))
        if fund_size is not None:
            is_active_or_theme = any(k in asset_type or k in name
                                     for k in ['主动', '主题', '混合', '精选', '成长',
                                               '新材料', '半导体', '医药', '医疗'])
            if is_active_or_theme and fund_size < 2.0:
                triggered.append({
                    '规则': '规模警戒',
                    '触发条件': f'规模{fund_size:.2f}亿<2亿',
                    '处理动作': '减仓或清仓' if fund_size < 0.5 else '关注',
                    '优先级': '高' if fund_size < 0.5 else '中',
                })

        # 5. 漂移警戒
        target_weight = _parse_fee(row.get('目标权重', None))
        if target_weight is not None and target_weight > 0:
            abs_drift = abs(current_weight - target_weight)
            rel_drift = abs_drift / target_weight
            if abs_drift > 0.02 or rel_drift > 0.20:
                direction = '超配' if current_weight > target_weight else '低配'
                triggered.append({
                    '规则': '漂移警戒',
                    '触发条件': f'{direction}：实际{current_weight*100:.1f}% vs 目标{target_weight*100:.1f}%',
                    '处理动作': '季度再平衡',
                    '优先级': '中',
                })

        # 6. 追涨警戒（从信号引擎的偏离均线数据）
        above_ma = row.get('偏离20日均线', row.get('偏离均线', None))
        if above_ma is not None and not pd.isna(above_ma):
            try:
                above_ma = float(above_ma)
                if above_ma > 0.05:
                    triggered.append({
                        '规则': '追涨警戒',
                        '触发条件': f'偏离均线{above_ma*100:.1f}%>5%',
                        '处理动作': '暂停下一批',
                        '优先级': '中',
                    })
            except (ValueError, TypeError):
                pass

        for t in triggered:
            t['代码'] = code
            t['名称'] = name
            t['类型'] = asset_type
            t['当前权重'] = f'{current_weight*100:.2f}%'
            alerts.append(t)

    result_df = pd.DataFrame(alerts)
    if not result_df.empty:
        priority_order = {'高': 0, '中': 1, '低': 2}
        result_df['排序'] = result_df['优先级'].map(priority_order).fillna(3)
        result_df = result_df.sort_values('排序').drop(columns='排序')
        col_order = ['代码', '名称', '类型', '当前权重', '规则', '触发条件', '处理动作', '优先级']
        result_df = result_df[[c for c in col_order if c in result_df.columns]]

    return result_df


def _check_cleanup_triggers(df, columns, config):
    """Sheet2: 清理预警"""
    cleanup_config = config.get('fund_cleanup', {})
    drawdown_threshold = cleanup_config.get('drawdown_threshold', -0.15)
    high_fee_threshold = cleanup_config.get('high_fee_threshold', 0.015)

    code_col = columns['code']
    name_col = columns['name']
    type_col = columns['type']
    channel_col = columns['channel']
    drawdown_col = columns.get('drawdown_pct', '回撤%')
    market_value_col = columns.get('market_value', '持仓市值')

    results = []

    for _, row in df.iterrows():
        code = str(row[code_col]).strip()
        name = str(row[name_col]).strip()
        channel = str(row.get(channel_col, '')).strip()
        asset_type = str(row.get(type_col, '')).strip()

        # 回撤
        drawdown = row.get(drawdown_col, 0)
        if pd.isna(drawdown):
            drawdown = 0
        drawdown = float(drawdown)

        # 费率
        fee = _parse_fee(row.get('总费率', None))

        # 连续跑输
        underperform_q = _parse_number(row.get('连续跑输季度', None))

        # 风格漂移
        style_drift = str(row.get('风格漂移', '')).strip()

        # 规模
        fund_size = _parse_number(row.get('基金规模(亿)', None))

        # metadata 里的建议动作
        suggestion = str(row.get('建议动作', '')).strip()

        triggers = []
        severity = 0

        # 回撤超阈值
        if drawdown <= drawdown_threshold:
            triggers.append(f'回撤{drawdown*100:.1f}%超阈值{drawdown_threshold*100:.0f}%')
            severity += 3

        # 费率偏高
        if fee is not None and fee >= high_fee_threshold:
            triggers.append(f'总费率{fee*100:.2f}%≥1.50%')
            severity += 2

        # 连续跑输
        if underperform_q is not None and underperform_q >= 3:
            triggers.append(f'连续{int(underperform_q)}季度跑输')
            severity += 3

        # 风格漂移
        if style_drift and style_drift not in ('', 'nan', '无', '待查'):
            triggers.append(f'风格漂移:{style_drift}')
            severity += 2

        # 规模过小
        if fund_size is not None and fund_size < 2.0:
            triggers.append(f'规模{fund_size:.2f}亿偏小')
            severity += 1 if fund_size >= 0.5 else 2

        # metadata 已标记替换
        if suggestion in ('替换', '替换/降权', '替换/合并'):
            triggers.append(f'已标记:{suggestion}')
            severity += 2

        if not triggers:
            continue

        if severity >= 5:
            action = '建议清理'
        elif severity >= 3:
            action = '重点观察'
        else:
            action = '关注'

        market_value = row.get(market_value_col, 0)
        if pd.isna(market_value):
            market_value = 0

        # 替代信息
        replace_code = str(row.get('替代代码', '')).strip()
        replace_name = str(row.get('替代名称', '')).strip()
        opinion = str(row.get('底仓意见', '')).strip()

        results.append({
            '代码': code,
            '名称': name,
            '类型': asset_type,
            '渠道': channel,
            '持仓市值': round(float(market_value), 0),
            '当前回撤': f'{drawdown*100:.1f}%',
            '触发条件': '；'.join(triggers),
            '严重程度': severity,
            '建议动作': action,
            '替代方案': f'{replace_code} {replace_name}'.strip() if replace_code not in ('', 'nan') else '',
            '底仓意见': opinion if opinion not in ('nan', '') else '',
            '你的判断': '',
            '备注': '',
        })

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df = result_df.sort_values('严重程度', ascending=False)

    return result_df


def _generate_pre_trade_check(df, columns, trigger_df):
    """Sheet3: 交易前核验（只列出需要操作的基金）"""
    code_col = columns['code']
    name_col = columns['name']
    channel_col = columns['channel']
    market_value_col = columns.get('market_value', '持仓市值')

    # 只对触发清理预警的基金做核验
    if trigger_df.empty:
        target_codes = set()
    else:
        target_codes = set(trigger_df['代码'].tolist())

    records = []
    for _, row in df.iterrows():
        code = str(row[code_col]).strip()
        if code not in target_codes:
            continue

        name = str(row[name_col]).strip()
        channel = str(row.get(channel_col, '')).strip()
        market_value = row.get(market_value_col, 0)
        if pd.isna(market_value):
            market_value = 0

        is_qdii = 'QDII' in str(row.get('类别', '')) or 'QDII' in name

        records.append({
            '代码': code,
            '名称': name,
            '渠道': channel,
            '持仓市值': round(float(market_value), 0),
            '持有天数': '',
            '赎回费率': '',
            '赎回费金额': '',
            '是否限购': '',
            '限购额度(万)': '',
            '是否QDII': '是' if is_qdii else '否',
            'QDII额度状态': '待查' if is_qdii else '—',
            '对应A类代码': '',
            '对应C类代码': '',
            'A/C费率对比': '',
            '短期赎回费是否抵消节省': '',
            '核验结论': '',
            '核验日期': '',
        })

    if not records:
        records.append({
            '代码': '',
            '名称': '（无需核验的基金）',
            '渠道': '',
            '持仓市值': '',
            '持有天数': '',
            '赎回费率': '',
            '赎回费金额': '',
            '是否限购': '',
            '限购额度(万)': '',
            '是否QDII': '',
            'QDII额度状态': '',
            '对应A类代码': '',
            '对应C类代码': '',
            'A/C费率对比': '',
            '短期赎回费是否抵消节省': '',
            '核验结论': '',
            '核验日期': '',
        })

    return pd.DataFrame(records)


def _generate_diagnosis_template(trigger_df):
    """Sheet4: 诊断分析"""
    if trigger_df.empty:
        return pd.DataFrame()

    records = []
    for _, row in trigger_df.iterrows():
        replace_info = row.get('替代方案', '')
        records.append({
            '代码': row['代码'],
            '名称': row['名称'],
            '触发条件': row['触发条件'],
            '同类排名(近1年)': '',
            '对应指数涨跌': '',
            '是市场跌还是基金烂': '',
            '费率是否合理': '',
            '风格是否漂移': '',
            '持仓重合度': '',
            '最终判断': '',
            '换仓目标': replace_info if replace_info not in ('nan', '') else '',
            '判断依据': '',
        })

    return pd.DataFrame(records)


def _generate_smart_money_template():
    """Sheet5: 聪明钱观察表"""
    records = [
        {
            '观察维度': 'ETF份额/净流入',
            '看什么': '指数下跌时ETF份额是否增加，净申购是否连续',
            '优先级': '最高',
            '偏多信号': '跌时份额增加，3-5日连续流入',
            '偏空信号': '指数跌、份额也降，或单日流入无连续性',
            '当前观察结果': '',
            '数据日期': '',
        },
        {
            '观察维度': '资金买宽基还是行业',
            '看什么': '流入沪深300/A500/中证500，还是主题ETF',
            '优先级': '高',
            '偏多信号': '宽基和主线行业同时流入',
            '偏空信号': '只流入债券/低波，市场仍防守',
            '当前观察结果': '',
            '数据日期': '',
        },
        {
            '观察维度': '成交量承接',
            '看什么': '放量下跌后是否缩量止跌',
            '优先级': '高',
            '偏多信号': '放量杀跌后跌幅收窄，后续缩量企稳',
            '偏空信号': '连续放量破位，抛压没有结束',
            '当前观察结果': '',
            '数据日期': '',
        },
        {
            '观察维度': '跌幅结构',
            '看什么': '谁抗跌、谁跌多但被买、谁跌多又被卖',
            '优先级': '中高',
            '偏多信号': '跌幅不小但资金流入（错杀/左侧布局）',
            '偏空信号': '跌很多且无资金承接',
            '当前观察结果': '',
            '数据日期': '',
        },
        {
            '观察维度': '连续性',
            '看什么': '1日/3日/5日/20日资金方向是否一致',
            '优先级': '最高',
            '偏多信号': '3-5日持续流入，跌幅逐渐收窄',
            '偏空信号': '一天流入后继续流出（噪声）',
            '当前观察结果': '',
            '数据日期': '',
        },
        {
            '观察维度': '估值分位',
            '看什么': 'PE/PB分位、股债性价比',
            '优先级': '中',
            '偏多信号': '估值分位低，基本面没有恶化',
            '偏空信号': '低估但现金流差、需求弱',
            '当前观察结果': '',
            '数据日期': '',
        },
        {
            '观察维度': '流动性与折溢价',
            '看什么': 'ETF规模、成交额、折溢价率',
            '优先级': '高',
            '偏多信号': '成交活跃，折溢价正常',
            '偏空信号': '高溢价追入，小规模ETF滑点大',
            '当前观察结果': '',
            '数据日期': '',
        },
    ]

    return pd.DataFrame(records)


def _generate_scoring_template(df, columns):
    """Sheet6: 换仓评分表（场内 + 有替代方案的目标）"""
    code_col = columns['code']
    name_col = columns['name']
    type_col = columns['type']
    channel_col = columns['channel']
    market_value_col = columns.get('market_value', '持仓市值')

    total_value = df[market_value_col].sum()
    if total_value <= 0:
        total_value = 1

    mask = df[channel_col].astype(str).str.strip() == '场内'
    field_df = df[mask]

    records = []
    for _, row in field_df.iterrows():
        market_value = row.get(market_value_col, 0)
        if pd.isna(market_value):
            market_value = 0
        current_pct = float(market_value) / total_value

        records.append({
            '候选资产': str(row[name_col]).strip(),
            '代码': str(row[code_col]).strip(),
            '类型': str(row.get(type_col, '')).strip(),
            '来源': '现持仓',
            '资金连续性(×0.20)': '',
            '成交承接(×0.15)': '',
            '估值吸引(×0.15)': '',
            '逻辑景气(×0.15)': '',
            '财报可信(×0.15)': '',
            '流动性(×0.10)': '',
            '费用透明(×0.10)': '',
            '综合分': '',
            '当前仓位': f'{current_pct*100:.1f}%',
            '目标仓位': '',
            '需调整': '',
            '建议动作': '',
        })

    # 从 metadata 的替代方案中提取候选目标
    replace_codes_seen = set()
    for _, row in df.iterrows():
        replace_str = str(row.get('替代代码', '')).strip()
        if not replace_str or replace_str in ('', 'nan', '待查'):
            continue
        for rc in replace_str.split('/'):
            rc = rc.strip()
            if rc and rc not in replace_codes_seen and len(rc) >= 5:
                replace_codes_seen.add(rc)
                replace_name = str(row.get('替代名称', '')).strip()
                records.append({
                    '候选资产': replace_name,
                    '代码': rc,
                    '类型': '',
                    '来源': '替代候选',
                    '资金连续性(×0.20)': '',
                    '成交承接(×0.15)': '',
                    '估值吸引(×0.15)': '',
                    '逻辑景气(×0.15)': '',
                    '财报可信(×0.15)': '',
                    '流动性(×0.10)': '',
                    '费用透明(×0.10)': '',
                    '综合分': '',
                    '当前仓位': '0%',
                    '目标仓位': '',
                    '需调整': '',
                    '建议动作': '待评估',
                })

    return pd.DataFrame(records)

def _generate_execution_template():
    """Sheet7: 执行计划（8步，4批建仓，8-12周，留15%现金）"""
    records = [
        {
            '步骤': '1-交易前核验',
            '触发条件': '确认赎回费/持有天数/限购/QDII额度/A-C份额',
            '推荐动作': '核验通过才进入下一步',
            '计划比例': '—',
            '计划金额': '',
            '价格条件': '—',
            '执行日期': '',
            '继续观察': '赎回费是否抵消节省',
            '停止条件': '赎回费过高（7天内1.5%）→ 等持有天数够',
            '状态': '',
        },
        {
            '步骤': '2-是否该动',
            '触发条件': '原基金长期跑输/高费/风格漂移/防守失效',
            '推荐动作': '先处理结构差资产',
            '计划比例': '—（决策步骤）',
            '计划金额': '',
            '价格条件': '—',
            '执行日期': '',
            '继续观察': '同类排名、对应指数、回撤',
            '停止条件': '只是单日普跌，基金质量没问题',
            '状态': '',
        },
        {
            '步骤': '3-目标有资金承接',
            '触发条件': 'ETF份额增加、净流入连续3-5日、成交活跃',
            '推荐动作': '列入目标池，准备第一批',
            '计划比例': '—（观察步骤）',
            '计划金额': '',
            '价格条件': '—',
            '执行日期': '',
            '继续观察': '3日/5日资金连续性',
            '停止条件': '只有单日流入，后续流出',
            '状态': '',
        },
        {
            '步骤': '4-第一批换入',
            '触发条件': '估值分位下降，财报/现金流未恶化，资金连续流入',
            '推荐动作': '赎回原基金 + 买入目标第一批',
            '计划比例': '25%',
            '计划金额': '',
            '价格条件': '低于20日均线可执行',
            '执行日期': '',
            '继续观察': 'PE/PB、现金流、景气度',
            '停止条件': '低估但基本面恶化',
            '状态': '',
        },
        {
            '步骤': '5-第二批换入',
            '触发条件': '再跌3-5%，但资金仍流入，成交未失控',
            '推荐动作': '买入目标第二批',
            '计划比例': '25%',
            '计划金额': '',
            '价格条件': '低于20日均线可执行，高于均线>5%延后',
            '执行日期': '',
            '继续观察': '跌幅、量能、ETF折溢价',
            '停止条件': '连续放量破位或资金大幅流出',
            '状态': '',
        },
        {
            '步骤': '6-第三批换入',
            '触发条件': '缩量止跌/站回关键均线/主线资金继续流入',
            '推荐动作': '买入目标第三批',
            '计划比例': '20%',
            '计划金额': '',
            '价格条件': '低于20日均线可执行，高于均线>5%延后',
            '执行日期': '',
            '继续观察': '企稳信号与成交量',
            '停止条件': '反弹无量、ETF高溢价',
            '状态': '',
        },
        {
            '步骤': '7-第四批/尾仓',
            '触发条件': '趋势确认向上，20日均线拐头',
            '推荐动作': '买入目标第四批，完成替换',
            '计划比例': '15%',
            '计划金额': '',
            '价格条件': '低于20日均线可执行',
            '执行日期': '',
            '继续观察': '趋势延续性',
            '停止条件': '追涨信号（偏离均线>5%）',
            '状态': '',
        },
        {
            '步骤': '8-留现金弹药',
            '触发条件': '市场仍弱、波动超承受范围、或无合适标的',
            '推荐动作': '保留现金/债券/货基缓冲',
            '计划比例': '15%',
            '计划金额': '',
            '价格条件': '—',
            '执行日期': '',
            '继续观察': '回撤、情绪、后续机会',
            '停止条件': '满仓且睡不着 → 说明仓位过重',
            '状态': '',
        },
    ]

    return pd.DataFrame(records)


def _generate_active_core_monitor(df, columns):
    """Sheet8: 主动底仓监控（从 metadata 中筛选底仓意见=留的基金）"""
    code_col = columns['code']
    name_col = columns['name']
    market_value_col = columns.get('market_value', '持仓市值')

    total_value = df[market_value_col].sum()
    if total_value <= 0:
        total_value = 1

    records = []
    for _, row in df.iterrows():
        opinion = str(row.get('底仓意见', '')).strip()
        if opinion not in ('留', '保留', '核心'):
            continue

        market_value = row.get(market_value_col, 0)
        if pd.isna(market_value):
            market_value = 0
        current_pct = float(market_value) / total_value

        records.append({
            '基金名称': str(row[name_col]).strip(),
            '代码': str(row[code_col]).strip(),
            '基金经理': str(row.get('基金经理', '')).strip(),
            '当前权重': f'{current_pct*100:.1f}%',
            '目标权重': str(row.get('目标权重', '')).strip(),
            '近1年排名分位': str(row.get('近1年排名分位', '')).strip(),
            '最大回撤': '',
            '经理变更': str(row.get('经理变更', '')).strip(),
            '规模(亿)': str(row.get('基金规模(亿)', '')).strip(),
            '风格漂移': str(row.get('风格漂移', '')).strip(),
            '本季度观察结论': '',
            '下一步动作': '',
        })

    if not records:
        records.append({
            '基金名称': '（metadata中无"底仓意见=留"的基金）',
            '代码': '',
            '基金经理': '',
            '当前权重': '',
            '目标权重': '',
            '近1年排名分位': '',
            '最大回撤': '',
            '经理变更': '',
            '规模(亿)': '',
            '风格漂移': '',
            '本季度观察结论': '',
            '下一步动作': '',
        })

    return pd.DataFrame(records)


def _generate_execution_log():
    """Sheet9: 执行记录"""
    records = [{
        '日期': '',
        '操作': '',
        '代码': '',
        '名称': '',
        '方向': '',
        '金额': '',
        '价格': '',
        '数量': '',
        '批次': '',
        '对应步骤': '',
        '触发原因': '',
        '价格条件是否满足': '',
        '执行前确认': '',
        '实际成交': '',
        '滑点': '',
        '备注': '',
    }]

    return pd.DataFrame(records)


def generate_cleanup_report(df, columns, config, output_dir):
    """
    主入口：生成基金清理与调仓决策工作簿（9个Sheet）
    自动同步 fund_metadata.xlsx
    """
    today = datetime.now().strftime('%Y%m%d')
    output_path = Path(output_dir) / f"基金清理决策_{today}.xlsx"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # 同步并合并 metadata
        df = _load_and_sync_metadata(df, columns)

        # Sheet1: 警戒线规则
        alerts_df = _check_alerts(df, columns, config)

        # Sheet2: 清理预警
        trigger_df = _check_cleanup_triggers(df, columns, config)

        # Sheet3: 交易前核验
        pre_trade_df = _generate_pre_trade_check(df, columns, trigger_df)

        # Sheet4: 诊断分析
        diagnosis_df = _generate_diagnosis_template(trigger_df)

        # Sheet5: 聪明钱观察
        smart_money_df = _generate_smart_money_template()

        # Sheet6: 换仓评分
        scoring_df = _generate_scoring_template(df, columns)

        # Sheet7: 执行计划
        execution_df = _generate_execution_template()

        # Sheet8: 主动底仓监控
        active_core_df = _generate_active_core_monitor(df, columns)

        # Sheet9: 执行记录
        log_df = _generate_execution_log()

        # 写入Excel
        with pd.ExcelWriter(str(output_path), engine='xlsxwriter') as writer:
            if not alerts_df.empty:
                alerts_df.to_excel(writer, sheet_name='警戒线规则', index=False)
            else:
                pd.DataFrame({'提示': ['当前无触发警戒线的基金']}).to_excel(
                    writer, sheet_name='警戒线规则', index=False)

            if not trigger_df.empty:
                trigger_df.to_excel(writer, sheet_name='清理预警', index=False)
            else:
                pd.DataFrame({'提示': ['当前无触发清理条件的基金']}).to_excel(
                    writer, sheet_name='清理预警', index=False)

            pre_trade_df.to_excel(writer, sheet_name='交易前核验', index=False)

            if not diagnosis_df.empty:
                diagnosis_df.to_excel(writer, sheet_name='诊断分析', index=False)
            else:
                pd.DataFrame({'提示': ['无需诊断']}).to_excel(
                    writer, sheet_name='诊断分析', index=False)

            smart_money_df.to_excel(writer, sheet_name='聪明钱观察', index=False)

            if not scoring_df.empty:
                scoring_df.to_excel(writer, sheet_name='换仓评分', index=False)
            else:
                pd.DataFrame({'提示': ['无候选资产']}).to_excel(
                    writer, sheet_name='换仓评分', index=False)

            execution_df.to_excel(writer, sheet_name='执行计划', index=False)

            active_core_df.to_excel(writer, sheet_name='主动底仓监控', index=False)

            log_df.to_excel(writer, sheet_name='执行记录', index=False)

            # 格式化
            workbook = writer.book
            header_fmt = workbook.add_format({
                'bold': True,
                'bg_color': '#4472C4',
                'font_color': 'white',
                'border': 1,
                'text_wrap': True,
                'valign': 'vcenter',
            })

            for sn in writer.sheets:
                ws = writer.sheets[sn]
                ws.set_row(0, 30, header_fmt)
                ws.set_column('A:A', 12)
                ws.set_column('B:B', 20)
                ws.set_column('C:Z', 16)
                ws.freeze_panes(1, 0)

        logger.info(f"[基金清理] 生成9个Sheet → {output_path}")
        return str(output_path)

    except Exception as e:
        logger.error(f"[基金清理] 生成失败: {e}", exc_info=True)
        return None