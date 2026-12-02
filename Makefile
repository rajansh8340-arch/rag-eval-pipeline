.PHONY: install test eval-all ui api clean

install:
	python -m pip install -r requirements.txt

test:
	python -m pytest tests/ -v --tb=short

eval-all:
	python run_eval.py --configs configs/fixed_chunk.yaml configs/semantic_chunk.yaml configs/hybrid_rerank.yaml configs/parent_child_hybrid.yaml --mock-llm

ui:
	python -m streamlit run app.py

api:
	python -m uvicorn api:app --reload --port 8000

clean:
	rm -rf data/chromadb reports/*.json reports/*.csv __pycache__ .pytest_cache
