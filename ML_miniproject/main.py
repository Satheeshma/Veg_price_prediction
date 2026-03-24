from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app1 import response_data, vegetables

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve index.html (same folder)
@app.get("/")
async def home():
    return FileResponse("index.html")

@app.get("/vegetables")
async def get_vegetable():
    data = await vegetables()
    return {"data": data}

@app.post("/data")
async def get_data(request: Request):
    req = await request.json()
    res = await response_data(req)
    return {"data": res}
