"""FastAPI app factory.

Run:  uvicorn app.main:create_app --factory --port 8010
"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .api.routes import router
from .config import Settings, get_settings
from .container import build_container
from .errors import AppError
from .llm.providers import LLMProvider
from .logging_setup import configure_logging, get_logger, log_event, request_id_var
from .retrieval.embeddings import CachedEmbedder
from .retrieval.rerank import Reranker

log = get_logger("http")

DESCRIPTION = """Evidence-grounded oncology intake over **synthetic** records.
Independent portfolio demonstration: not affiliated with any company, not medical advice,
not clinically validated, not HIPAA-compliant."""


def error_body(code: str, message: str, details: object = None) -> dict:
    return {"error": {"code": code, "message": message, "details": details or {}, "request_id": request_id_var.get()}}


def create_app(
    settings: Settings | None = None,
    *,
    embedder: CachedEmbedder | None = None,
    reranker: Reranker | None = None,
    llm_provider: LLMProvider | None = None,
    use_llm_from_settings: bool = True,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    container = build_container(
        settings, embedder=embedder, reranker=reranker, llm_provider=llm_provider, use_llm_from_settings=use_llm_from_settings
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        container.state.close()  # flush and close the optional state database

    app = FastAPI(
        title="OncoIntake AI",
        lifespan=lifespan,
        version=__version__,
        description=DESCRIPTION,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.container = container
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:  # unhandled: log with request id, return the standard error shape
            log_event(log, "unhandled_error", 40, path=request.url.path, error=repr(exc))
            response = JSONResponse(error_body("internal_error", "An unexpected error occurred."), status_code=500)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        log_event(
            log,
            "request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            ms=round((time.perf_counter() - started) * 1000, 1),
        )
        request_id_var.reset(token)
        return response

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(error_body(exc.code, exc.message, exc.details), status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        problems = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return JSONResponse(error_body("validation_error", "The request is invalid.", {"problems": problems}), status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return JSONResponse(error_body(code, str(exc.detail)), status_code=exc.status_code)

    app.include_router(router)
    return app
