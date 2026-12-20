"""urllib HTTPS transport, no redirects or SDK; key exists only in request headers."""
import http.client
import socket
import urllib.error
import urllib.request
from . import common as io

LIMIT = 2*1024*1024
RETRYABLE_HTTP = {408, 409, 425, 429, 500, 502, 503, 504}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def redact(text, key):
    return str(text).replace(key, '[REDACTED]') if key else str(text)


def request(base_url, payload, key, timeout):
    opener = urllib.request.build_opener(NoRedirect())
    req = urllib.request.Request(base_url+'/chat/completions', data=io.canonical(payload),
        headers={'Authorization': 'Bearer '+key, 'Content-Type': 'application/json', 'Accept': 'application/json'}, method='POST')
    try:
        with opener.open(req, timeout=timeout) as response:
            raw = response.read(LIMIT+1)
            status = response.status
            response_id = response.headers.get('x-request-id')
        if len(raw) > LIMIT:
            return dict(status='invalid_response', http_status=status, error='response exceeded2MiB', retryable=False)
        text = redact(raw.decode('utf-8', errors='replace'), key)
        try:
            value = io.decode(text)
        except (ValueError, UnicodeError):
            return dict(status='invalid_response', http_status=status, raw_body=text, error='non-JSON response', retryable=False)
        return dict(status='http_ok', http_status=status, body=value, request_id=response_id, retryable=False)
    except urllib.error.HTTPError as exc:
        try:
            body = redact(exc.read(LIMIT).decode('utf-8', errors='replace'), key)
        except (OSError, http.client.HTTPException):
            body = 'could not read error response'
        finally:
            exc.close()
        retryable = exc.code in RETRYABLE_HTTP
        try:
            after = float(exc.headers.get('Retry-After', 0))
        except (ValueError, TypeError, AttributeError):
            after = 0.
        return dict(status='http_retryable' if retryable else 'http_fatal', http_status=exc.code,
            raw_body=body, error='HTTP '+str(exc.code), retryable=retryable, retry_after=max(0., min(after, 30.)))
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, http.client.HTTPException) as exc:
        return dict(status='network_error', error=redact(exc, key), retryable=True,
            charge_uncertain=True, note='server may have processed request before connection failed')
