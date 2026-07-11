from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "GraphRAG API is running. Use POST /api/ask to query."}

def test_ask_endpoint_exists():
    # We test that the endpoint exists. We expect a 422 Unprocessable Entity
    # if we send an empty body instead of a 404, proving the route exists.
    response = client.post("/ask", json={})
    assert response.status_code == 422
