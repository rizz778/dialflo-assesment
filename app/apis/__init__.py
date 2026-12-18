"""API router package."""
from app.apis.analyze import router as analyze_router
from app.apis.health import router as health_router
from app.apis.ui import router as ui_router

__all__ = ["analyze_router", "health_router", "ui_router"]
