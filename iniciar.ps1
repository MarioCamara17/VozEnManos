<#
.SYNOPSIS
    Instala y abre VozEnManos AI en Windows.

.DESCRIPTION
    Crea el entorno virtual si falta, instala las dependencias, descarga el
    modelo de manos de MediaPipe cuando es necesario, ejecuta el diagnóstico y
    abre el juego. Se puede ejecutar desde cualquier carpeta.

.PARAMETER SoloInstalar
    Prepara el entorno y termina sin abrir la interfaz.

.PARAMETER SinPausa
    No espera a que se presione Enter al terminar.

.PARAMETER AppArgs
    Argumentos adicionales para 06_jugar.py, por ejemplo: --practicar

.EXAMPLE
    .\iniciar.ps1

.EXAMPLE
    .\iniciar.ps1 -SoloInstalar

.EXAMPLE
    .\iniciar.ps1 --practicar
#>
param(
    [switch]$SoloInstalar,
    [switch]$SinPausa,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Pause-IfNeeded {
    if (-not $SinPausa -and $Host.Name -eq "ConsoleHost") {
        Read-Host "Presiona Enter para cerrar" | Out-Null
    }
}

Write-Host ""
Write-Host "  VozEnManos AI - instalacion y arranque" -ForegroundColor Green
Write-Host "  Proyecto: $PSScriptRoot"
Write-Host ""

# 1. Elegir un Python compatible (3.11 a 3.13; se prefiere 3.11).
$pythonExe = $null
$pythonArgs = @()

foreach ($version in @("3.11", "3.12", "3.13")) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py "-$version" --version *> $null
        if ($LASTEXITCODE -eq 0) {
            $pythonExe = "py"
            $pythonArgs = @("-$version")
            break
        }
    }
}

if (-not $pythonExe) {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $versionCode = & python -c "import sys; print(sys.version_info.major * 100 + sys.version_info.minor)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $versionCode -and [int]$versionCode -ge 311 -and [int]$versionCode -le 313) {
            $pythonExe = "python"
        }
    }
}

if (-not $pythonExe) {
    Write-Host "No se encontro Python 3.11-3.13." -ForegroundColor Red
    Write-Host "Instala Python 3.11 x64 desde https://www.python.org/downloads/"
    Write-Host "y marca la opcion 'Add Python to PATH'. Luego vuelve a ejecutar este script."
    Pause-IfNeeded
    exit 1
}

# 2. Crear el entorno virtual si falta.
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Step "Creando entorno virtual .venv"
    & $pythonExe @pythonArgs -m venv .venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPython)) {
        Write-Host "No se pudo crear el entorno virtual." -ForegroundColor Red
        Pause-IfNeeded
        exit 1
    }
} else {
    Write-Step "Usando el entorno virtual existente"
}

# 3. Instalar dependencias.
Write-Step "Instalando dependencias (puede tardar la primera vez)"
& $venvPython -m pip install --upgrade pip --disable-pip-version-check
if ($LASTEXITCODE -ne 0) {
    Write-Host "Aviso: no se pudo actualizar pip; se intentara instalar igualmente." -ForegroundColor Yellow
}

& $venvPython -m pip install -r requirements.txt --disable-pip-version-check
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Fallo la instalacion de dependencias." -ForegroundColor Red
    Write-Host "Revisa tu conexion a Internet y vuelve a ejecutar:"
    Write-Host "  .\iniciar.ps1 -SoloInstalar"
    Pause-IfNeeded
    exit 1
}

# 4. Descargar el modelo oficial de manos si falta.
$handModel = Join-Path $PSScriptRoot "models\hand_landmarker.task"
if (-not (Test-Path $handModel)) {
    Write-Step "Descargando el modelo de manos de MediaPipe"
    & $venvPython descargar_modelo.py
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $handModel)) {
        Write-Host "No se pudo descargar models/hand_landmarker.task." -ForegroundColor Red
        Write-Host "Revisa tu conexion o ejecuta: python descargar_modelo.py --forzar"
        Pause-IfNeeded
        exit 1
    }
}

# 5. Diagnostico rapido sin camara.
Write-Step "Verificando el entorno"
& $venvPython -m vozenmanos doctor --sin-camara
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "El diagnostico reporto fallos. Revisa los mensajes de arriba." -ForegroundColor Yellow
}

if ($SoloInstalar) {
    Write-Step "Entorno listo. Abre el juego con: .\iniciar.ps1"
    Pause-IfNeeded
    exit 0
}

# 6. Abrir el juego.
Write-Step "Abriendo VozEnManos AI"
& $venvPython 06_jugar.py @AppArgs
$exitCode = $LASTEXITCODE

if ($exitCode -ne 0) {
    Write-Host ""
    Write-Host "El juego termino con codigo $exitCode." -ForegroundColor Yellow
    Write-Host "Ejecuta el diagnostico con: .\.venv\Scripts\python.exe -m vozenmanos doctor"
}
Pause-IfNeeded
exit $exitCode
