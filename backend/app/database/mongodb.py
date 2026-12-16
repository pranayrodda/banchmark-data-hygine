from functools import lru_cache

from pymongo import MongoClient
from pymongo.database import Database

from ..config import get_settings


@lru_cache(maxsize=1)
def get_mongo_client() -> MongoClient:
    settings = get_settings()
    return MongoClient(
        settings.mongodb_uri,
        serverSelectionTimeoutMS=settings.mongodb_server_selection_timeout_ms,
    )


def get_database() -> Database:
    return get_mongo_client()[get_settings().mongodb_database]


def ping_database() -> None:
    get_database().command("ping")


def close_mongo_client() -> None:
    if get_mongo_client.cache_info().currsize:
        get_mongo_client().close()
        get_mongo_client.cache_clear()
