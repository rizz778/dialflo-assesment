"""FastAPI application entrypoint.

Initializes logging, loads the inference Predictor once, attaches it to
`app.state`, and mounts API routers from `app.apis`.
"""
from __future__ import annotations

import logging

from fastapi import FastAPI

from app.apis import analyze_router, health_router, ui_router, ws_analyze_router
from app.core.settings import APP_TITLE, LOG_LEVEL
from app.service.inference import Predictor

if not logging.getLogger("dialflo").handlers:
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

predictor = Predictor()

app = FastAPI(title=APP_TITLE)
app.state.predictor = predictor
app.include_router(ui_router)
app.include_router(health_router)
app.include_router(analyze_router)
app.include_router(ws_analyze_router)
