@echo off
setlocal
echo Context Compiler - OpenRouter free Gemma pilot
echo Up to 48 synthetic prompts. Completed requests will be skipped.
pushd "%~dp0" || exit /b 1
uv run --python 3.12 --with httpx==0.26.0 --with python-dotenv==1.0.1 -m scripts.live_pilot
set "result=%errorlevel%"
popd
if not "%result%"=="0" (
  echo Pilot stopped. Check the error above. Run again to resume.
) else (
  echo Pilot finished. Results saved in the project folder.
)
pause
exit /b %result%