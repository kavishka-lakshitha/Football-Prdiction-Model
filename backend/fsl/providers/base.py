"""Shared HTTP behaviour: timeouts, bounded retries with back-off, and explicit failures (never silent fallbacks)."""
import time
import httpx


class ProviderError(RuntimeError):
    pass


class NotConfigured(ProviderError):
    pass


class Provider:
    name, base, needs_key = "base", "", True

    def __init__(self, key="", transport=None, retries=3, backoff=1.0):
        self.key, self.retries, self.backoff = key, retries, backoff
        self.http = httpx.Client(base_url=self.base, timeout=30, transport=transport, follow_redirects=True,
                                 headers={"User-Agent": "football-slip-lab/1.0"})

    @property
    def configured(self):
        return bool(self.key) or not self.needs_key

    def get(self, path, headers=None, **params):
        if not self.configured:
            raise NotConfigured(f"{self.name}: API key not set")
        err = None
        for i in range(self.retries):
            try:
                r = self.http.get(path, params=params or None, headers=headers)
                if r.status_code == 200:
                    return r
                err = f"HTTP {r.status_code}"
                if r.status_code in (400, 401, 403, 404, 422):
                    break
                wait = float(r.headers.get("retry-after", 0) or 0)
            except httpx.HTTPError as e:
                err, wait = type(e).__name__, 0          # never include the URL: it can carry the key
            if i + 1 < self.retries:
                time.sleep(min(max(wait, self.backoff * 2 ** i), 30))
        raise ProviderError(f"{self.name}: {err}")
