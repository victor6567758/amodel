Title: Inventory summary

## Description
Finance wants one number for how much stock is worth.

## Acceptance criteria
- [ ] GET /summary returns total_items (count of distinct items) and total_units (sum of quantities)
- [ ] GET /summary returns total_value, the sum of quantity times price, rounded to 2 decimals
- [ ] With an empty inventory every field is 0
