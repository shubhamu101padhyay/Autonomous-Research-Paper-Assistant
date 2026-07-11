from fastapi import FastAPI
import uvicorn
from api.routes.query_routes import router as query_router

app = FastAPI(
    title="Autonomous Research Paper Assistant API",
    description="FastAPI Backend for the GraphRAG pipeline",
    version="1.0.0"
)

app.include_router(query_router, prefix="/api")

# We add a root redirect or simple status endpoint
@app.get("/")
def read_root():
    return {"status": "ok", "message": "GraphRAG API is running. Use POST /api/ask to query."}

# To make the URL exact as requested (http://localhost:8000/ask), include it at root as well:
app.include_router(query_router)
from api.routes.insights_routes import router as insights_router
# ...
app.include_router(insights_router, prefix="/api")
if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
