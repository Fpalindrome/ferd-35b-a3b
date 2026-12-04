.PHONY: test smoke install

test:
	CUDA_VISIBLE_DEVICES="" python -m pytest -q

smoke:
	CUDA_VISIBLE_DEVICES="" python scripts/chat.py --dry-run --no-thinking --prompt "hello"

install:
	python -m pip install -e ".[hf]"
