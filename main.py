
import logging
import sqlite3
import threading

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_engine import SQLModel
from database import run_sql

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("sql-api")

inference_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.engine = SQLModel()

    yield

    app.state.engine = None


app = FastAPI(
    title="AI Text-to-SQL API",
    version="1.0.0",
    lifespan=lifespan
)


class QueryRequest(BaseModel):

    question: str = Field(
        min_length=3,
        max_length=500
    )


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": app.state.engine.name,
        "device": app.state.engine.device
    }


@app.get("/schema")
def schema():

    return {
        "table": "employees",
        "columns": [
            "id", "name", "department", "salary"
        ]
    }


@app.post("/query")
def query(request: QueryRequest):

    question = request.question.strip()

    if len(question) < 3:

        raise HTTPException(
            status_code=422,
            detail="Please enter a valid question."
        )

    try:

        with inference_lock:

            sql, latency = (
                app.state.engine.generate_sql(question)
            )

    except Exception:

        logger.exception("Inference failed")

        raise HTTPException(
            status_code=500,
            detail="Model inference failed."
        )

    try:

        result = run_sql(sql)

    except (sqlite3.Error, ValueError):

        logger.warning("Generated query rejected")

        raise HTTPException(
            status_code=422,
            detail={
                "message": "Generated SQL is invalid or unauthorized.",
                "sql": sql
            }
        )

    logger.info(
        "Query completed | latency=%.4f | rows=%d",
        latency,
        len(result["rows"])
    )

    return {
        "question": question,
        "sql": sql,
        "columns": result["columns"],
        "rows": result["rows"],
        "truncated": result["truncated"],
        "inference_seconds": latency,
        "model": app.state.engine.name
    }
