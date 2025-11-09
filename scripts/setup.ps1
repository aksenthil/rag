$ErrorActionPreference = "Stop"
python --version
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Write-Host "Setup complete. Run 'scripts\\run.ps1' to start the app." -ForegroundColor Green


