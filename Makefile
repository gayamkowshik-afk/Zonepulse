.PHONY: install check tune backtest analyse export report app test all
install:
	pip install -r requirements-dev.txt
check:
	python -m zonepulse check
tune:
	python -m zonepulse tune
backtest:
	python -m zonepulse backtest
analyse:
	python -m zonepulse personas && python -m zonepulse anomalies
report:
	python -m zonepulse report
export:
	python -m zonepulse export
app:
	streamlit run app/streamlit_app.py
test:
	pytest -q
all: check tune backtest analyse report export
