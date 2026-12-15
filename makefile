PY = usage.py analysis.py baselines.py webapi.py

run: $(PY)

$(PY):
	python $@

clean:
	rm -rf __pycache__/ .ipynb_checkpoints/

install:
	pip install --upgrade pip setuptools wheel
	pip install -r requirements.txt

readme:
	grip README.md

html:
	grip --export README.md

.PHONY: run $(PY) clean install readme html