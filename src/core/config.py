from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SwiftEats"
    app_env: str = "dev"

    # 后端基础设施连接串
    database_url: str = "mysql+pymysql://swifteats:swifteats_pwd@127.0.0.1:3306/swifteats"
    redis_url: str = "redis://127.0.0.1:6380/0"
    rabbitmq_url: str = "amqp://swifteats:swifteats@127.0.0.1:5672/"

    # 多级缓存参数（防雪崩随机抖动 + 空值防穿透 + 互斥锁超时）
    l1_cache_maxsize: int = 512
    l1_cache_ttl_sec: int = 30
    l2_base_ttl_sec: int = 300
    l2_ttl_jitter_sec: int = 90
    l2_null_ttl_sec: int = 60
    mutex_lock_ttl_sec: int = 5

    # 智能客服大模型配置（阶段四使用）
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"


@lru_cache
def get_settings() -> Settings:
    return Settings()