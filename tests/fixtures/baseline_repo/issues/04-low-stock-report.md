Title: Low-stock report

## Description
Purchasing wants to see what is running out.

## Acceptance criteria
- [ ] GET /items/low-stock returns items with quantity at or below the threshold query parameter, default 5
- [ ] The result is sorted by quantity ascending
- [ ] GET /items/low-stock must keep working even though GET /items/{id} exists
