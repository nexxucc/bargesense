.PHONY: check lint test eval
check: lint test
lint:
	uv run ruff check src tests app
test:
	uv run pytest -q
eval:
	uv run python -m bargesense.eval --config configs/train.yaml
