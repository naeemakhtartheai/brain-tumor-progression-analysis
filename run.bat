@echo off
REM One-click setup and launch for Windows
cd /d "%~dp0"
if not exist venv (
  py -3.12 -m venv venv 2>nul || python -m venv venv
)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || (echo. & echo Installation failed. See the messages above. & pause & exit /b 1)
streamlit run app.py
