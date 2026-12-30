from collections.abc import Iterator
from sys import modules

import pytest


@pytest.fixture(autouse=True)
def isolate_request_state() -> Iterator[None]:
    def reset() -> None:
        main = modules.get("app.main")
        if main is not None:
            main.rate_limiter.reset()
            main.ws_ticket_store.reset()

        sms = modules.get("app.sms")
        if sms is not None:
            with sms._sms_log_lock:
                sms.sms_log.clear()

    reset()
    try:
        yield
    finally:
        reset()
