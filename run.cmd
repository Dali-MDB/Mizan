@echo off
rem The challenge's run command, from the root of the repository (Windows cmd or PowerShell):
rem     run tasks.json answers.json   [--resume] [-v]
setlocal
if "%~2"=="" (echo usage: run tasks.json answers.json [--resume] [-v] 1>&2 & exit /b 2)
set "TASKS=%~f1"
set "OUT=%~f2"
set "PY=%~dp0legal-workbench\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
pushd "%~dp0legal-workbench"
shift
shift
"%PY%" -m wb.cli "%TASKS%" -o "%OUT%" --config config\competition.yaml %1 %2 %3 %4
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
