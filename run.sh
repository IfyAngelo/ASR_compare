#!/bin/sh
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "First run: creating a private Python environment and installing the packages. This takes a few minutes."
  python3 -m venv .venv
  . .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
else
  . .venv/bin/activate
fi
python app.py
