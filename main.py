from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from routers import sales, name_prediction
from services.name_prediction_model import classifier

app = FastAPI()

# Mount static directory for UI
app.mount("/static", StaticFiles(directory="static"), name="static")

# Register routers
app.include_router(sales.router)
app.include_router(name_prediction.router)


@app.get("/")
def read_root():
    return {"message": "Hello Vishnu 🚀, FastAPI is working! Visit /static/index.html for UI."}

@app.get("/metrics")
def get_metrics():
    return classifier.cross_validate()
