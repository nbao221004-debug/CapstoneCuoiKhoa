"""FastAPI app: demo page, POST /v1/ocr, GET /health. Models load once at startup."""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from service.ocr_service import MAX_BYTES, MODEL_VERSION, OcrService, RequestError

STATIC = Path(__file__).parent / "static"
logging.basicConfig(level=logging.INFO, format="%(message)s")


def create_app(service_factory: Callable[[], OcrService] = OcrService.from_env) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service_factory()
        yield

    app = FastAPI(title="Vietnamese OCR", version=MODEL_VERSION, lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def demo() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": MODEL_VERSION}

    @app.post("/v1/ocr")
    async def ocr(
        request: Request,
        file: Annotated[UploadFile, File()],
        conf_threshold: Annotated[str | None, Form()] = None,
    ):
        data = await file.read(MAX_BYTES + 1)
        try:
            return await run_in_threadpool(request.app.state.service.run, data, conf_threshold)
        except RequestError as error:
            return JSONResponse({"error": str(error)}, status_code=error.status)
        except Exception:
            logging.getLogger("ocr").exception("ocr failed")
            return JSONResponse({"error": "Lỗi xử lý ảnh, vui lòng thử lại."}, status_code=500)

    return app


app = create_app()
