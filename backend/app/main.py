
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.database.database import check_database_connection
from app.routes import (
    auth,
    history,
    contacts,
    location,
    monitoring,
    risk,
    sos,
)
from app.utils.constants import APP_NAME, APP_VERSION


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs when GuardAI API starts and shuts down.
    """

    database_connected = await check_database_connection()

    if database_connected:
        print("MongoDB connected successfully")
    else:
        print("WARNING: MongoDB is not connected")

    yield

    print("GuardAI API shutting down")


app = FastAPI(
    title=f"{APP_NAME} API",
    description="AI-Powered Women Safety Application",
    version=APP_VERSION,
    lifespan=lifespan,
)


# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        # Local development
        "http://localhost:5173",
        "http://127.0.0.1:5173",

        # Previous Vercel frontend
        "https://guard-ai-mauve.vercel.app",

        # Railway production frontend
        "https://lovely-vibrancy-production-be6ee5f0.up.railway.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# ROUTES
# ==========================================

app.include_router(auth.router)
app.include_router(contacts.router)
app.include_router(location.router)
app.include_router(sos.router)
app.include_router(history.router)
app.include_router(risk.router)
app.include_router(monitoring.router)


# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
async def root():
    return {
        "project": APP_NAME,
        "version": APP_VERSION,
        "status": "running",
        "message": "GuardAI API is running successfully",
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": APP_NAME,
    }
