@echo off
REM Windows entry point mirroring the Makefile targets.
REM Usage: make.bat setup ^| data ^| eval ^| test ^| lint
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"
set "PYTHON=%~1"
if "%PYTHON%"=="" set "PYTHON=python"
set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=help"

if not defined CCR_DATA_ROOT set "CCR_DATA_ROOT=%ROOT%data\student_release"

goto :%TARGET%
goto :help

:setup
%PYTHON% -m pip install --upgrade pip
if errorlevel 1 exit /b 1
%PYTHON% -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
%PYTHON% -m pip install -e . --no-deps
exit /b %errorlevel%

:data
%PYTHON% tools\prepare_data.py --data-root "%CCR_DATA_ROOT%" --resolve-rotation
exit /b %errorlevel%

:eval
%PYTHON% -m ccr.evaluate --split val
exit /b %errorlevel%

:test
%PYTHON% -m pytest tests --cov=ccr --cov-report=term-missing --cov-report=xml
exit /b %errorlevel%

:lint
%PYTHON% -m ruff check src tools tests predict.py
if errorlevel 1 exit /b 1
%PYTHON% -m ruff format --check src tools tests predict.py
exit /b %errorlevel%

:help
echo make.bat setup   - install pinned dependencies
echo make.bat data    - build derived datasets
echo make.bat eval    - validate and write reports/metrics.json
echo make.bat test    - unit tests with coverage
echo make.bat lint    - ruff check
exit /b 0
