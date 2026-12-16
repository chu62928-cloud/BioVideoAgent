"""Bounded retries for provider and public catalog transport."""
import random
import time

import httpcore
import httpx
import openai
import requests


def http_status(error):
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return status


def is_transient(error):
    status = http_status(error)
    if status is not None:
        return status in {429, 500, 502, 503, 504}
    return isinstance(error, (openai.APIConnectionError, httpx.TransportError,
                              httpcore.RemoteProtocolError, requests.Timeout,
                              requests.ConnectionError)) and not isinstance(
                                  error, (requests.exceptions.SSLError, httpx.UnsupportedProtocol))


def retry_transport(send, *, max_retries=3, sleep_fn=None, on_failure=None, retryable=is_transient):
    sleep_fn = sleep_fn or time.sleep
    for attempt in range(max_retries + 1):
        try:
            return send()
        except Exception as error:
            if not retryable(error):
                raise
            retry = attempt < max_retries
            if on_failure:
                on_failure(error, retry)
            if not retry:
                raise
            sleep_fn(2 ** (attempt + 1) + random.uniform(0, .4))
