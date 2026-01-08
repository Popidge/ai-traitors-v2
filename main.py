"""AI Traitors - Main application entry point."""

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes import router
from src.config import config

# Create FastAPI app
app = FastAPI(
    title="AI Traitors",
    description="Multi-agent AI experiment in memory and social deduction",
    version="0.1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.on_event("startup")
async def startup_event():
    """Validate configuration on startup."""
    error = config.validate()
    if error:
        print(f"Configuration error: {error}")
        print("Please set OPENROUTER_API_KEY in your .env file")
    else:
        print("AI Traitors server starting up...")
        print(f"Using model: {config.OPENROUTER_MODEL}")


def main():
    """Run the application."""
    import uvicorn

    print(f"Starting AI Traitors server on {config.HOST}:{config.PORT}")
    uvicorn.run(
        "main:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG
    )


if __name__ == "__main__":
    main()
