from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
from gradio_client import Client

# ── App setup ─────────────────────────────────────────────
app = FastAPI(
    title="Text Summarisation API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Hugging Face Space client ────────────────────────────
client = Client("skwembeproff/testfalcon")

# ── Request model ─────────────────────────────────────────
class FindingsRequest(BaseModel):
    findings: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "findings": "The lungs are clear..."
            }
        }
    )

# ── Response model ────────────────────────────────────────
class ImpressionResponse(BaseModel):
    impression: str

# ── Health check ──────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "message": "API is running"}

# ── Main endpoint ─────────────────────────────────────────
@app.post("/summarise", response_model=ImpressionResponse)
def summarise(request: FindingsRequest):

    if not request.findings.strip():
        raise HTTPException(
            status_code=422,
            detail="findings cannot be empty"
        )

    try:
        result = client.predict(
            prompt=request.findings,
            api_name="/generate"
        )

        return ImpressionResponse(impression=result)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# ── Local run ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)