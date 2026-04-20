.PHONY: install run test lint clean

install:
	pip install -r requirements.txt

run:
	streamlit run app.py

test:
	python tests/test_pipeline.py
	python tests/test_weather.py

lint:
	python -m py_compile app.py shared.py utils/*.py pages/*.py tests/*.py && echo "All files compile OK"

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; \
	find . -name "*.pyc" -delete 2>/dev/null; \
	echo "Cleaned."
