"""The FastAPI app (blueprint §9; Day 11). Run with ``uv run ae api`` (or ``make api``).

Security controls wired here: strict CORS (the dashboard origin only), security headers on every
response, a request-size cap, SlowAPI rate limits, generic error bodies, and the OpenAPI docs
switchable off (``AE_API_DOCS=false``). Auth, roles and audit live in ``deps.py``, ``auth.py``
and ``audit.py``; the routes are in ``routes/``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded

from alert_explainer import __version__
from alert_explainer.api import deps
from alert_explainer.api.routes import admin, alerts, auth, detect
from alert_explainer.api.services import Services, build_services
from alert_explainer.config import Settings, get_settings

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}
DOCS_PATHS = ("/docs", "/openapi.json", "/docs/oauth2-redirect")


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    s = settings or get_settings()
    svc = services or build_services(s)
    docs = s.api_docs
    app = FastAPI(
        title="Alert Explainer API",
        version=__version__,
        description="ML detects, the LLM only explains. Identifiers are pseudonymised; "
        "analysts can reveal them, and every reveal is audited.",
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.state.services = svc
    deps.LIMITS.update(
        {
            "login": s.rate_limit_login,
            "explain": s.rate_limit_explain,
            "detect": s.rate_limit_detect,
        }
    )
    deps.limiter.reset()
    app.state.limiter = deps.limiter

    @app.exception_handler(RateLimitExceeded)
    async def _rate_limited(request: Request, exc: RateLimitExceeded) -> Response:
        return JSONResponse(
            {"detail": "Too many requests"},
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": "60"},
        )

    @app.middleware("http")
    async def _limits_and_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        length = request.headers.get("content-length")
        if length is not None and (not length.isdigit() or int(length) > s.max_upload_bytes):
            response: Response = JSONResponse(
                {"detail": "Request body too large"},
                status_code=413,
            )
        else:
            response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            if k == "Content-Security-Policy" and request.url.path in DOCS_PATHS:
                continue  # Swagger UI needs its scripts; the docs are off outside development
            response.headers.setdefault(k, v)
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(s.cors_origins),
        allow_credentials=False,  # bearer tokens, no cookies
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(auth.router)
    app.include_router(alerts.router)
    app.include_router(detect.router)
    app.include_router(admin.router)
    return app


def run(host: str = "127.0.0.1", port: int = 8000) -> None:  # pragma: no cover - manual
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, proxy_headers=False)
