import pandas as pd
import logging
from dataclasses import dataclass
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class Alert:
    level: str
    category: str
    message: str
    code: str = ""


def check_all_alerts(df, allocation_df, columns, config):
    """运行全部预警规则（所有阈值从config.yaml读取）"""
    alerts = []
    thresholds = config['alerts']
    targets = config['allocation_targets']

    code_col = columns['code']
    name_col = columns['name']
    ratio_col = columns['position_ratio']
    pnl_col = columns['pnl_pct']
    drawdown_col = columns.get('drawdown_pct')
    asset_col = columns['asset_class']

    # 1. 单只仓位超限
    for _, row in df.iterrows():
        ratio = row.get(ratio_col, 0)
        if pd.notna(ratio) and ratio > thresholds['single_position_max']:
            alerts.append(Alert(
                level="red", category="仓位超限",
                message=f"{row[name_col]}({row[code_col]}) 仓位{ratio:.1%} > {thresholds['single_position_max']:.0%}",
                code=str(row[code_col])
            ))

    # 2. 单类资产超限
    for _, row in allocation_df.iterrows():
        if row['当前比例'] > thresholds['single_class_max']:
            alerts.append(Alert(
                level="red", category="类别超限",
                message=f"[{row[asset_col]}] 占比{row['当前比例']:.1%} > {thresholds['single_class_max']:.0%}"
            ))

    # 3. 总权益超限
    equity_classes = ['股票', '混合基金']
    equity_ratio = allocation_df[allocation_df[asset_col].isin(equity_classes)]['当前比例'].sum()
    if equity_ratio > thresholds['total_equity_max']:
        alerts.append(Alert(
            level="red", category="权益超限",
            message=f"总权益仓位{equity_ratio:.1%} > {thresholds['total_equity_max']:.0%}"
        ))

    # 4. 回撤预警（使用单只回撤%列，而非浮动盈亏%）
    if drawdown_col and drawdown_col in df.columns:
        for _, row in df.iterrows():
            dd = row.get(drawdown_col)
            if pd.notna(dd) and dd < 0:
                if dd <= thresholds['drawdown_red']:
                    alerts.append(Alert(
                        level="red", category="回撤红灯",
                        message=f"{row[name_col]}({row[code_col]}) 回撤{dd:.1%} ≤ {thresholds['drawdown_red']:.0%}",
                        code=str(row[code_col])
                    ))
                elif dd <= thresholds['drawdown_yellow']:
                    alerts.append(Alert(
                        level="yellow", category="回撤黄灯",
                        message=f"{row[name_col]}({row[code_col]}) 回撤{dd:.1%} ≤ {thresholds['drawdown_yellow']:.0%}",
                        code=str(row[code_col])
                    ))
    else:
        # 降级：没有回撤列时用浮动盈亏%
        for _, row in df.iterrows():
            pnl = row.get(pnl_col)
            if pd.notna(pnl) and pnl < 0:
                if pnl <= thresholds['drawdown_red']:
                    alerts.append(Alert(
                        level="red", category="回撤红灯",
                        message=f"{row[name_col]}({row[code_col]}) 浮亏{pnl:.1%}",
                        code=str(row[code_col])
                    ))
                elif pnl <= thresholds['drawdown_yellow']:
                    alerts.append(Alert(
                        level="yellow", category="回撤黄灯",
                        message=f"{row[name_col]}({row[code_col]}) 浮亏{pnl:.1%}",
                        code=str(row[code_col])
                    ))

    # 5. 配置偏离
    for _, row in allocation_df.iterrows():
        asset_name = row[asset_col]
        target = targets.get(asset_name, 0)
        deviation = row['当前比例'] - target
        if abs(deviation) > thresholds['deviation_warn']:
            alerts.append(Alert(
                level="yellow", category="配置偏离",
                message=f"[{asset_name}] 偏离{deviation:+.1%}（目标{target:.0%} 当前{row['当前比例']:.1%}）"
            ))

    alerts.sort(key=lambda a: (0 if a.level == "red" else 1))
    logger.info(f"预警: {len([a for a in alerts if a.level=='red'])}红 {len([a for a in alerts if a.level=='yellow'])}黄")
    return alerts