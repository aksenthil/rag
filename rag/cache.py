import os
from typing import Any, Optional
from diskcache import Cache


class DiskKVCache:
	def __init__(self, cache_dir: str) -> None:
		os.makedirs(cache_dir, exist_ok=True)
		self._cache = Cache(cache_dir)

	def get(self, key: str, default: Optional[Any] = None) -> Any:
		return self._cache.get(key, default=default)

	def set(self, key: str, value: Any, expire: Optional[int] = None) -> None:
		self._cache.set(key, value, expire=expire)

	def clear(self) -> None:
		self._cache.clear()

	def close(self) -> None:
		self._cache.close()


