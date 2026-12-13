from app.schemas import Item, ItemCreate


class InventoryStore:
    """In-memory storage. Deliberately simple so the agent has little to get wrong."""

    def __init__(self) -> None:
        self._items: dict[int, Item] = {}
        self._next_id = 1

    def add(self, data: ItemCreate) -> Item:
        item = Item(id=self._next_id, **data.model_dump())
        self._items[item.id] = item
        self._next_id += 1
        return item

    def get(self, item_id: int) -> Item | None:
        return self._items.get(item_id)

    def list_all(self) -> list[Item]:
        return list(self._items.values())

    def reset(self) -> None:
        self._items.clear()
        self._next_id = 1


store = InventoryStore()
