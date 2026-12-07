@echo off
chcp 65001 > nul
cd /d "%~dp0"
if not exist .venv (
  echo 처음 실행: 가상환경을 만들고 패키지를 설치합니다...
  python -m venv .venv
  call .venv\Scripts\activate.bat
  python -m pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)
python app.py
pause
