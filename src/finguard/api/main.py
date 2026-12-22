from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI

from finguard.api.routes.chat import router as chat_router
from finguard.graph.workflow import _default_graph

logging.basicConfig(level=logging.INFO)
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the models once when the server starts, so the first customer
    # question is not slow.
    _default_graph()
    yield


app = FastAPI(title="FinGuard AI", version="0.1.0", lifespan=lifespan)
app.include_router(chat_router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}