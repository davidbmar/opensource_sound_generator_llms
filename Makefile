export PYTHONPATH := $(CURDIR)

.PHONY: install dev backend frontend test clean

install: ## Install all dependencies
	python3.13 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r backend/requirements.txt
	cd frontend && npm install

dev: ## Start both backend and frontend dev servers
	@echo "Starting backend on :8000 and frontend on :5173..."
	@trap 'kill 0' EXIT; \
	.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload & \
	cd frontend && npm run dev & \
	wait

backend: ## Start backend only
	.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

frontend: ## Start frontend only
	cd frontend && npm run dev

test: ## Run backend tests
	.venv/bin/python -m pytest backend/tests/ -v

build: ## Build frontend for production
	cd frontend && npm run build

clean: ## Remove build artifacts and caches
	rm -rf .venv frontend/node_modules frontend/dist __pycache__ .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'
