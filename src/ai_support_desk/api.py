from fastapi import FastAPI

app = FastAPI(title="AI Support Desk")

@app.get("/health")
def health() -> dict[str,str]:
    return {"status": "ok"}