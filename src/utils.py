#utils.py
import asyncio
import json
import logging
from functools import wraps
from typing import Any, Callable

#--------------------------------------------------------
#                   fast api server
#--------------------------------------------------------

logger = logging.getLogger(__name__)

def _safe_serialize(value: Any, max_len: int = 2000) -> str:

    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        try:
            text = str(value)
        except Exception:
            text = f"<unserializable type={type(value).__name__}>"
    if len(text) > max_len:
        return text[:max_len] + "... (truncated)"
    return text


def log_return(name: str | None = None, truncate: int = 2000) -> Callable:

    def decorator(func: Callable):
        tag = name or getattr(func, "__qualname__", "<callable>")
        func_logger = logging.getLogger(getattr(func, "__module__", __name__))

        if asyncio.iscoroutinefunction(func):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                result = await func(*args, **kwargs)
                try:
                    func_logger.info("return [%s]: %s", tag, _safe_serialize(result, truncate))
                except Exception:
                    func_logger.exception("failed to log return for %s", tag)
                return result

            return async_wrapper
        else:
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                result = func(*args, **kwargs)
                try:
                    func_logger.info("return [%s]: %s", tag, _safe_serialize(result, truncate))
                except Exception:
                    func_logger.exception("failed to log return for %s", tag)
                return result

            return sync_wrapper

    return decorator
