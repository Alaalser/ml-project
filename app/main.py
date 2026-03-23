from time import perf_counter

from fastapi import FastAPI


app = FastAPI(title="ML Project API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(features: list[float]) -> dict[str, float]:
    """
    Dummy prediction endpoint.
    Replace this logic with your real model inference call.
    """
    start = perf_counter()
    prediction = sum(features) / len(features) if features else 0.0
    latency_ms = (perf_counter() - start) * 1000
    return {"prediction": prediction, "latency_ms": round(latency_ms, 3)}
