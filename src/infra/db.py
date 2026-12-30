import redis

from src import config


def get_redis_client():
    return redis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT, decode_responses=True)


def is_online(client) -> bool:
    try:
        return bool(client.ping())
    except redis.RedisError:
        return False
