.PHONY: test smoke install

test:
	CUDA_VISIBLE_DEVICES="-1" HF_HUB_OFFLINE=1 python -m pytest -q

smoke:
	CUDA_VISIBLE_DEVICES="-1" HF_HUB_OFFLINE=1 python scripts/chat.py --dry-run --no-thinking --prompt "hello"

install:
	python -m pip install -e ".[hf]"
