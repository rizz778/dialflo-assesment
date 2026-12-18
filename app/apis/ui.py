"""Minimal single-page UI endpoint."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.core.settings import FRONTEND_INDEX_PATH

router = APIRouter(tags=["ui"])


@router.get("/", include_in_schema=False)
async def ui_index() -> FileResponse:
    if not FRONTEND_INDEX_PATH.is_file():
        raise HTTPException(status_code=404, detail="UI bundle not found.")
    return FileResponse(FRONTEND_INDEX_PATH, media_type="text/html")
