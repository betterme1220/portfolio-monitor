import yaml
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def load_config(config_path=None):
    """加载配置文件"""
    if config_path is None:
        config_path = Path(__file__).parent.parent / 'config.yaml'

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 兼容字段映射
    # cash_codes 统一用 cash_like_codes
    config['cash_codes'] = config.get('cash_like_codes', [])

    # data 配置统一
    data_source = config.get('data_source', {})
    config['data'] = {
        'retry_times': data_source.get('retry_times', 3),
        'retry_delay': data_source.get('retry_delay', 5),
    }

    logger.debug(f"配置加载完成: {config_path}")
    return config