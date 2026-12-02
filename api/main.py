"""FastAPI entry point for the local Teny web application."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from api.config import load_app_config
from api.logging_setup import configure_logging
from api.routes.design import router as design_router
from api.routes.teny import router as teny_router
from api.runtime import application_root, prepare_data_root, resolve_data_root

ROOT = application_root()
DATA_ROOT = resolve_data_root(ROOT)
prepare_data_root(DATA_ROOT)
WEB_DIR = ROOT / "web"
CONFIG = load_app_config(ROOT)
logger = configure_logging(DATA_ROOT)

app = FastAPI(
    title=CONFIG.name,
    description="Local design workstation by Project Studio Design. No language model is connected.",
    version=CONFIG.version,
)
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
app.include_router(design_router)
app.include_router(teny_router)
app.state.checks_root = DATA_ROOT
templates = Jinja2Templates(directory=WEB_DIR / "templates")


def error_content(detail: object) -> dict[str, str]:
    """Public error body. Internal exception text is not copied here."""
    if isinstance(detail, dict):
        code = detail.get("error", "request_invalid")
        message = detail.get("message", "")
        if not isinstance(code, str) or not code or len(code) > 64:
            code = "request_invalid"
        if not isinstance(message, str) or len(message) > 300:
            message = ""
        content = {"error": code}
        if message:
            content["message"] = message
        return content
    text = str(detail)
    return {"error": text[:200]}


@app.exception_handler(HTTPException)
async def http_exception(request: Request, exc: HTTPException):
    """Stable JSON for refused requests. Validation text is a fixed sentence."""
    return JSONResponse(status_code=exc.status_code, content=error_content(exc.detail))


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception):
    """Return a stable error code. Details stay in the log, not in the response."""
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content=error_content(exc.detail))
    logger.exception("unhandled path=%s", request.url.path)
    return JSONResponse(status_code=500, content={"error": "internal_error"})


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "teny-web",
        "name": CONFIG.name,
        "version": CONFIG.version,
        "mode": CONFIG.mode,
        "model": CONFIG.model_state,
        "model_enabled": CONFIG.model_enabled,
    }


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"app_name": CONFIG.name, "version": CONFIG.version},
    )
