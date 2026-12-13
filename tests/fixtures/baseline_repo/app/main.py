from fastapi import FastAPI

from app.schemas import Item, ItemCreate
from app.store import store

app = FastAPI(title="Inventory Service")


@app.post("/items", response_model=Item, status_code=201)
def create_item(data: ItemCreate) -> Item:
    return store.add(data)


@app.get("/items", response_model=list[Item])
def list_items() -> list[Item]:
    return store.list_all()
