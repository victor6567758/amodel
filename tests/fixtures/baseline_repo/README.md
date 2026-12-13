# Inventory Service (target repo)

A deliberately tiny FastAPI service. It is the project the AI agent works on.
Push this folder to its own GitHub repository (see the main README, step 3).

    pip install -r requirements.txt
    pytest -q
    ruff check .
    uvicorn app.main:app --reload
