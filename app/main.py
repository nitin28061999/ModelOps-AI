
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.routes import router
from app.config import Settings
from app.db.session import get_db
from app.logging_config import configure_logging
from app.middleware import RequestIDMiddleware

settings = Settings()

configure_logging(settings.log_level)

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
)
app.add_middleware(RequestIDMiddleware)
app.include_router(router)

@app.get("/health/live", tags=["Health"])
def liveness():
    return {"status": "alive"}


@app.get("/health/ready", tags=["Health"])
def readiness(db: Annotated[Session, Depends(get_db)]):
    # sourcery skip: raise-from-previous-error
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ready", "database": "connected"}
    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Database is unavailable",
        )
