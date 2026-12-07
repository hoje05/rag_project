@echo off
chcp 65001 > nul
cd /d "%~dp0"
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
echo GPU가 있으면 먼저 https://pytorch.org 에서 CUDA용 torch를 설치하세요.
python -m pip install -r requirements.txt -r requirements-models.txt
pause
