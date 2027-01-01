from collections import deque
from time import monotonic
from threading import Lock
from fastapi import Response
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

requests = Counter("crack_requests", "HTTP responses", ["status"])
latency = Histogram("crack_duration_seconds", "API response time")
invalid = Gauge("crack_invalid_last_minute", "Rejected predictions in last 60 seconds, capped at 10000")
recent = deque(maxlen=10000)
lock = Lock()

def count_recent():
    with lock:
        cutoff = monotonic() - 60
        while recent and recent[0] <= cutoff:
            recent.popleft()
        return len(recent)

invalid.set_function(count_recent)
for code in (200, 400, 413, 415, 422, 500):
    requests.labels(str(code))

def install_metrics(app):
    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.middleware("http")
    async def collect(request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)
        start = monotonic()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            latency.observe(monotonic() - start)
            requests.labels(str(status)).inc()
            if request.url.path == "/predict" and status in (400, 413, 415, 422):
                with lock:
                    recent.append(monotonic())
