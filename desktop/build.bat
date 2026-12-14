@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv || exit /b 1
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt || exit /b 1
python -m PyInstaller --noconfirm --onedir --windowed --name FissurAI --collect-all transformers --collect-all torch --collect-all skimage app.py || exit /b 1
echo Build: dist\FissurAI\FissurAI.exe
pause
