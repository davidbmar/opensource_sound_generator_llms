"""FastAPI application entry point."""

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import HOST, PORT
from backend.routes import system, models, generate
from backend.models.manager import ModelManager
from backend.cache import GenerationCache

app = FastAPI(
    title="Open Source Sound Generator",
    description="Test and compare open-source audio generation models",
    version="0.1.0",
)

# CORS for frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model manager and generation cache
manager = ModelManager()
generation_cache = GenerationCache()

# Inject manager and cache into routes
models.set_manager(manager)
generate.set_manager(manager)
generate.set_cache(generation_cache)

# Register routes
app.include_router(system.router)
app.include_router(models.router)
app.include_router(generate.router)


@app.get("/api/health")
def health():
    return {"status": "ok"}


def main():
    uvicorn.run(
        "backend.main:app",
        host=HOST,
        port=PORT,
        reload=True,
    )


if __name__ == "__main__":
    main()
