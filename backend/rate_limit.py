"""
Shared slowapi Limiter instance. Lives in its own module (rather than
main.py) so routers can import it for their @limiter.limit(...) decorators
without a circular import — main.py imports every router, so a router
can't import back from main.py.
"""
from __future__ import annotations

from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
