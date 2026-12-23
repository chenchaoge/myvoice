@echo off
rem Windows entry: find Python 3.10+ and pass all arguments to narrate.py (stdlib only, no venv needed).
rem This file is kept ASCII-only on purpose: cmd.exe misreads non-ASCII text in .cmd files.
setlocal
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "QV_SCRIPT=%~dp0narrate.py"
py -3.11 -c "" >nul 2>nul && goto use_py311
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && goto use_py3
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && goto use_python
echo [myvoice] Python 3.10 or newer was not found. Install Python 3.11 from python.org, then retry. 1>&2
exit /b 2
:use_py311
py -3.11 "%QV_SCRIPT%" %*
exit /b %errorlevel%
:use_py3
py -3 "%QV_SCRIPT%" %*
exit /b %errorlevel%
:use_python
python "%QV_SCRIPT%" %*
exit /b %errorlevel%
