$ErrorActionPreference = "Stop"
if (-Not (Test-Path ".\.venv\Scripts\Activate.ps1")) {
  Write-Host "Virtual env not found. Run scripts\setup.ps1 first." -ForegroundColor Yellow
  exit 1
}
.\.venv\Scripts\Activate.ps1
streamlit run app.py


