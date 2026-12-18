"""API router package."""
from app.apis.analyze import router as analyze_router
from app.apis.health import router as health_router

__all__ = ["analyze_router", "health_router"]
