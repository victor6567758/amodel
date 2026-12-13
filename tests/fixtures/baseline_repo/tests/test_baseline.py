def test_create_and_list_items(client):
    created = client.post("/items", json={"name": "bolt", "quantity": 10, "price": 0.25})
    assert created.status_code == 201
    assert created.json()["id"] == 1

    listed = client.get("/items")
    assert listed.status_code == 200
    assert [i["name"] for i in listed.json()] == ["bolt"]


def test_rejects_negative_quantity(client):
    response = client.post("/items", json={"name": "nut", "quantity": -1, "price": 1})
    assert response.status_code == 422

