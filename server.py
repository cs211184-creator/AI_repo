import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI(title="Foundry Image Tool", version="1.0.0")

AZURE_ENDPOINT = "https://aicoe-resource.openai.azure.com/openai/v1/"
API_KEY = "9KY5cHHxAsfIjPi5KfNJBZGz5jfl8g3nE72UOrp91uxVD4UDMG1fJQQJ99BKACHYHv6XJ3w3AAAAACOGrqHE"
DEPLOYMENT = "FLUX.1-Kontext-pro"
client = OpenAI(base_url=AZURE_ENDPOINT, api_key=API_KEY)

class ImgReq(BaseModel):
    prompt: str
    size: str = "1024x1024"
    n: int = 1

@app.post("/generate-image")
def generate_image(req: ImgReq):
    if not API_KEY:
        raise HTTPException(500, "AZURE_OPENAI_API_KEY not set")

    if not req.prompt.strip():
        raise HTTPException(400, "prompt required")

    img = client.images.generate(
        model=DEPLOYMENT,
        prompt=req.prompt,
        n=req.n,
        size=req.size
    )

    b64 = img.data[0].b64_json
    if not b64:
        raise HTTPException(500, "No b64_json returned")

    # Return base64 to the agent/UI
    return {"b64_png": b64}
