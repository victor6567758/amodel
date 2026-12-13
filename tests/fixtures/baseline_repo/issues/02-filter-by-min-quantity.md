Title: Filter the item list by minimum quantity

## Description
Let clients ask only for items that are well stocked.

## Acceptance criteria
- [ ] GET /items?min_quantity=N returns only items whose quantity is greater than or equal to N
- [ ] GET /items without min_quantity still returns every item
- [ ] A negative min_quantity returns status 422
