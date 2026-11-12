@echo off
cd /d "%~dp0"
if not exist .venv (
  echo First run: creating a private Python environment and installing the packages. This takes a few minutes.
  python -m venv .venv
  call .venv\Scripts\activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
python app.py
pause
