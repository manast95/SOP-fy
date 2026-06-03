.PHONY: setup index ask eval app test api clean

# Uses whatever `python3` resolves to in your PATH (3.14 on this machine)
PYTHON := python3
SRC := src

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	@echo "✓ Setup complete. Copy .env.example -> .env and add your API keys."

index:
	$(PYTHON) scripts/02_build_index.py

# Usage: make ask Q="What is the CTR threshold?"   (omit Q for interactive mode)
ask:
	$(PYTHON) scripts/03_ask.py $(if $(Q),"$(Q)",)

eval:
	$(PYTHON) scripts/04_run_eval.py

app:
	streamlit run app/streamlit_app.py

test:
	$(PYTHON) -m pytest tests/ -v

api:
	uvicorn api.main:app --reload --port 8000

clean:
	rm -rf chroma_db/ __pycache__ .pytest_cache
	find . -name "*.pyc" -delete
	@echo "✓ Cleaned build artefacts and vector store."
