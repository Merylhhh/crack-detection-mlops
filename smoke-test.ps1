param(
    [string]$BaseUrl = "http://localhost:8000"
)

$ErrorActionPreference = "Stop"
$BaseUrl = $BaseUrl.TrimEnd("/")

Write-Host ""
Write-Host "========== SMOKE TEST | Crack Detection MLOps ==========" -ForegroundColor Cyan
Write-Host ""

try {
    Write-Host "GET $BaseUrl/health"

    $health = Invoke-WebRequest `
        -Uri "$BaseUrl/health" `
        -UseBasicParsing `
        -TimeoutSec 15

    if ($health.StatusCode -ne 200) {
        throw "Health check failed"
    }

    Write-Host "[OK] HTTP 200" -ForegroundColor Green
    Write-Host $health.Content
    Write-Host ""

    Write-Host "GET $BaseUrl/model-card"

    $response = Invoke-WebRequest `
        -Uri "$BaseUrl/model-card" `
        -UseBasicParsing `
        -TimeoutSec 15

    if ($response.StatusCode -ne 200) {
        throw "Model card unavailable"
    }

    $models = $response.Content | ConvertFrom-Json

    if (-not $models.classification.version -or
        -not $models.segmentation.version) {
        throw "Model versions missing"
    }

    Write-Host "[OK] HTTP 200" -ForegroundColor Green
    Write-Host ""

    Write-Host "ResNet-18 : $($models.classification.version)"
    Write-Host "U-Net     : $($models.segmentation.version)"

    Write-Host ""
    Write-Host "SMOKE TEST PASSED" -ForegroundColor Green
    Write-Host ""

    exit 0
}
catch {
    Write-Host ""
    Write-Host "SMOKE TEST FAILED" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
