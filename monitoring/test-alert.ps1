$bad = [System.IO.Path]::GetTempFileName()
try {
    Set-Content -Path $bad -Value 'invalid image' -Encoding ascii
    foreach ($i in 1..5) {
        $code = curl.exe -sS -o NUL -w "%{http_code}" -F "file=@$bad;type=image/png;filename=invalid.png" http://localhost:8000/predict
        Write-Host "POST /predict $i -> HTTP $code"
        if ($code -notin @("400","413","415","422")) { throw "Unexpected response $code" }
        Start-Sleep -Seconds 1
    }
} finally {
    Remove-Item -LiteralPath $bad
}
curl.exe -sS http://localhost:8000/metrics | Select-String "^crack_invalid_last_minute "
