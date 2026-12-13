Title: Adjust stock by a delta

## Description
Warehouse staff receive and ship goods. They send a positive or negative change instead of the new total.

## Acceptance criteria
- [ ] POST /items/{id}/adjust with {"delta": 5} increases the quantity by 5 and returns the updated item
- [ ] A negative delta decreases the quantity
- [ ] If the adjustment would make the quantity negative, return status 409 and leave the quantity unchanged
- [ ] Adjusting an unknown item returns status 404
