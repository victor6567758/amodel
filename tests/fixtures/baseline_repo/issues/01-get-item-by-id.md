Title: Get a single item by id

## Description
Clients need to fetch one inventory item without downloading the whole list.

## Acceptance criteria
- [ ] GET /items/{id} returns the item as JSON with status 200 when it exists
- [ ] GET /items/{id} returns status 404 when no item has that id
- [ ] GET /items/{id} returns status 422 when the id is not an integer
