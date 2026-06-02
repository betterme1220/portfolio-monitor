import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
import schedule

# 确保 output 文件夹存在
Path('output').mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_loader import load_portfolio
from market_fetcher import fetch_all_prices
from calculator import calculate_market_values, calculate_position_ratios, calculate_pnl, calculate_asset_allocation, calculate_drawdown
from alert_checker import check_all_alerts
from report_generator import generate_daily_report
from writeback import writeback_to_portfolio
from config_loader import load_config
from high_watermark import update_high_watermark
from history_fetcher import fetch_history_for_portfolio
from signal_engine import run_signal_engine
from signal_report import generate_signal_report, append_signal_history
from backtest_engine import run_backtest
from signal_validator import run_signal_validation

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('output/monitor.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


def is_trading_day():
    """判断交易日（周一到周五）"""
    return datetime.now().weekday() < 5


def run_monitor(quick_mode=False):
    """日常监控流程"""
    config = load_config()
    columns = config['excel']['columns']
    cash_codes = config.get('cash_codes', [])
    data_config = config.get('data', {})

    mode_text = "快速模式" if quick_mode else "完整模式"
    logger.info("="*50)
    logger.info(f"持仓监控启动 [{mode_text}] {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    logger.info("="*50)

    try:
        # 第1步：读取持仓
        file_path = config['paths']['portfolio_file']
        sheet_name = config['excel']['sheet_name']
        df = load_portfolio(file_path, sheet_name, columns)

        # 第2步：拉取行情
        prices = fetch_all_prices(df, columns, cash_codes, data_config, quick_mode)

        # 第3步：计算市值、权重和盈亏
        df = calculate_market_values(df, prices, columns, cash_codes)
        df = calculate_position_ratios(df, columns)
        df = calculate_pnl(df, columns, cash_codes)

        # 更新高水位及回撤
        hwm = update_high_watermark(prices, cash_codes)
        df = calculate_drawdown(df, columns, hwm, cash_codes)

        allocation_df = calculate_asset_allocation(df, columns)

        # 第4步：预警检查
        alerts = check_all_alerts(df, allocation_df, columns, config)
        red_count = len([a for a in alerts if a.level == 'red'])
        yellow_count = len([a for a in alerts if a.level == 'yellow'])
        logger.info(f"预警: {red_count} 红, {yellow_count} 黄")

        # 第5步：生成日报
        report_path = generate_daily_report(df, allocation_df, alerts, config, quick_mode)

        # 第6步：回写持仓表
        writeback_to_portfolio(file_path, sheet_name, df, columns)

        # 第7步：保存快照
        snapshot_dir = Path(config['paths']['output_dir']) / 'snapshots'
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = snapshot_dir / f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"
        df.to_excel(snapshot_path, index=False)

        total_value = df[columns['market_value']].sum()
        logger.info("="*50)
        logger.info("日常监控完成！")
        logger.info(f"报告位置: {report_path}")
        logger.info(f"总资产: {total_value:,.2f} 元")
        logger.info(f"预警: {red_count} 红, {yellow_count} 黄")
        logger.info("="*50)

    except Exception as e:
        logger.error(f"日常监控出错: {e}", exc_info=True)
        print(f"\n❌ 出错: {e}")


# 以下函数只在对应参数触发时运行
def run_signal_only():
    config = load_config()
    columns = config['excel']['columns']
    cash_codes = config.get('cash_codes', [])
    signal_config = config.get('signals', {})

    logger.info("="*50)
    logger.info("信号观察表模式")
    logger.info("="*50)

    try:
        file_path = config['paths']['portfolio_file']
        sheet_name = config['excel']['sheet_name']
        df = load_portfolio(file_path, sheet_name, columns)
        data_config = config.get('data', {})
        prices = fetch_all_prices(df, columns, cash_codes, data_config, quick_mode=True)
        df = calculate_market_values(df, prices, columns, cash_codes)
        df = calculate_position_ratios(df, columns)
        df = calculate_pnl(df, columns, cash_codes)
        hwm = update_high_watermark(prices, cash_codes)
        df = calculate_drawdown(df, columns, hwm, cash_codes)

        history_data = fetch_history_for_portfolio(df, columns, cash_codes, signal_config)
        df = run_signal_engine(df, history_data, columns, cash_codes, signal_config)
        report_path = generate_signal_report(df, columns, config['paths']['output_dir'])
        append_signal_history(df, columns, config['paths']['output_dir'])

        logger.info(f"信号观察表已生成: {report_path}")
        print(f"\n✅ 信号观察表已生成: {report_path}")

    except Exception as e:
        logger.error(f"信号观察表出错: {e}", exc_info=True)
        print(f"\n❌ 出错: {e}")


def run_backtest_standalone():
    config = load_config()
    columns = config['excel']['columns']
    cash_codes = config.get('cash_codes', [])

    logger.info("="*50)
    logger.info("回测模式启动")
    logger.info("="*50)

    try:
        file_path = config['paths']['portfolio_file']
        sheet_name = config['excel']['sheet_name']
        df = load_portfolio(file_path, sheet_name, columns)
        report_path = run_backtest(df, columns, cash_codes, config)
        if report_path:
            logger.info(f"回测完成: {report_path}")
            print(f"\n✅ 回测报告: {report_path}")
    except Exception as e:
        logger.error(f"回测出错: {e}", exc_info=True)
        print(f"\n❌ 出错: {e}")


def run_validate_standalone():
    config = load_config()
    logger.info("="*50)
    logger.info("信号验证模式启动")
    logger.info("="*50)
    try:
        report_path = run_signal_validation(config)
        if report_path:
            logger.info(f"验证完成: {report_path}")
            print(f"\n✅ 验证报告: {report_path}")
    except Exception as e:
        logger.error(f"验证出错: {e}", exc_info=True)
        print(f"\n❌ 出错: {e}")


def run_cleanup_only():
    from fund_cleanup import generate_cleanup_report
    config = load_config()
    columns = config['excel']['columns']
    cash_codes = config.get('cash_codes', [])
    logger.info("="*50)
    logger.info("基金清理决策模式")
    logger.info("="*50)
    try:
        file_path = config['paths']['portfolio_file']
        sheet_name = config['excel']['sheet_name']
        df = load_portfolio(file_path, sheet_name, columns)
        data_config = config.get('data', {})
        prices = fetch_all_prices(df, columns, cash_codes, data_config, quick_mode=True)
        df = calculate_market_values(df, prices, columns, cash_codes)
        hwm = update_high_watermark(prices, cash_codes)
        df = calculate_drawdown(df, columns, hwm, cash_codes)
        report_path = generate_cleanup_report(df, columns, config, config['paths']['output_dir'])
        logger.info(f"基金清理决策工作簿: {report_path}")
        print(f"\n✅ 基金清理决策工作簿: {report_path}")
    except Exception as e:
        logger.error(f"基金清理出错: {e}", exc_info=True)
        print(f"\n❌ 出错: {e}")


def run_rebalance_only():
    from rebalance_engine import generate_rebalance_report
    config = load_config()
    columns = config['excel']['columns']
    cash_codes = config.get('cash_codes', [])
    signal_config = config.get('signals', {})

    logger.info("="*50)
    logger.info("ETF再平衡模式")
    logger.info("="*50)
    try:
        file_path = config['paths']['portfolio_file']
        sheet_name = config['excel']['sheet_name']
        df = load_portfolio(file_path, sheet_name, columns)
        data_config = config.get('data', {})
        prices = fetch_all_prices(df, columns, cash_codes, data_config, quick_mode=True)
        df = calculate_market_values(df, prices, columns, cash_codes)
        df = calculate_position_ratios(df, columns)
        hwm = update_high_watermark(prices, cash_codes)
        df = calculate_drawdown(df, columns, hwm, cash_codes)
        history_data = fetch_history_for_portfolio(df, columns, cash_codes, signal_config)
        df = run_signal_engine(df, history_data, columns, cash_codes, signal_config)
        report_path = generate_rebalance_report(df, columns, config, config['paths']['output_dir'], force=True)
        logger.info(f"再平衡建议: {report_path}")
        print(f"\n✅ 再平衡建议已生成: {report_path}")
    except Exception as e:
        logger.error(f"再平衡出错: {e}", exc_info=True)
        print(f"\n❌ 出错: {e}")


def run_scheduler():
    logger.info("="*50)
    logger.info("定时任务模式启动")
    logger.info("="*50)

    def job_quick():
        if is_trading_day():
            logger.info("[定时] 快速模式")
            run_monitor(quick_mode=True)
        else:
            logger.info("[定时] 非交易日，跳过")

    def job_full():
        if is_trading_day():
            logger.info("[定时] 完整模式")
            run_monitor(quick_mode=False)
        else:
            logger.info("[定时] 非交易日，跳过")

    schedule.every().day.at("09:35").do(job_quick)
    schedule.every().day.at("11:35").do(job_quick)
    schedule.every().day.at("15:05").do(job_full)
    schedule.every().day.at("21:00").do(job_full)

    print("\n✅ 定时任务已启动，保持窗口打开即可")
    while True:
        schedule.run_pending()
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description='持仓监控系统')
    parser.add_argument('--quick', action='store_true', help='快速模式（仅场内）')
    parser.add_argument('--signal', action='store_true', help='只生成信号观察表')
    parser.add_argument('--backtest', action='store_true', help='运行策略回测')
    parser.add_argument('--validate', action='store_true', help='运行信号验证')
    parser.add_argument('--cleanup', action='store_true', help='基金清理工作簿')
    parser.add_argument('--rebalance', action='store_true', help='ETF再平衡建议')
    parser.add_argument('--schedule', action='store_true', help='定时任务模式')
    args = parser.parse_args()

    if args.cleanup:
        run_cleanup_only()
    elif args.rebalance:
        run_rebalance_only()
    elif args.signal:
        run_signal_only()
    elif args.backtest:
        run_backtest_standalone()
    elif args.validate:
        run_validate_standalone()
    elif args.schedule:
        run_scheduler()
    else:
        run_monitor(quick_mode=args.quick)


if __name__ == '__main__':
    main()