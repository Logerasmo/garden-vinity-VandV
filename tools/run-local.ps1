#Requires -Version 5.1

$ErrorActionPreference = 'Stop'
$pipelineArgs = $args
$ollama = (Get-Command ollama.exe).Source
$uv = (Get-Command uv.exe).Source
$port = 11589
$endpoint = "http://127.0.0.1:$port"
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $port)
try {
    $listener.ExclusiveAddressUse = $true
    $listener.Start()
} catch {
    throw "Порт $port занят или недоступен. Проверьте, не идёт ли уже локальный прогон."
} finally {
    $listener.Stop()
}
$projectRoot = Split-Path -Parent $PSScriptRoot
$logRoot = Join-Path $projectRoot 'dataset-data/logs'
$null = New-Item -ItemType Directory -Path $logRoot -Force
$logDirectory = New-Item -ItemType Directory -Path (Join-Path $logRoot ('dataset-ollama-' + [guid]::NewGuid()))
$serverLog = Join-Path $logDirectory.FullName 'server.log'
$ollamaEnvironment = @{
    OLLAMA_HOST = "127.0.0.1:$port"
    OLLAMA_NO_CLOUD = '1'
    OLLAMA_VULKAN = '1'
    OLLAMA_IGPU_ENABLE = '1'
    OLLAMA_NUM_PARALLEL = '1'
    OLLAMA_MAX_LOADED_MODELS = '1'
}
$previousEnvironment = @{}
try {
    foreach ($setting in $ollamaEnvironment.GetEnumerator()) {
        $previousEnvironment[$setting.Key] = [Environment]::GetEnvironmentVariable($setting.Key, 'Process')
        [Environment]::SetEnvironmentVariable($setting.Key, $setting.Value, 'Process')
    }
    $server = Start-Process -FilePath $ollama -ArgumentList 'serve' -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logDirectory.FullName 'stdout.log') -RedirectStandardError $serverLog
} finally {
    foreach ($setting in $previousEnvironment.GetEnumerator()) {
        if ($null -eq $setting.Value) {
            Remove-Item -LiteralPath "Env:$($setting.Key)" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($setting.Key, $setting.Value, 'Process')
        }
    }
}

$exitCode = 1
$ready = $false
try {
    $deadline = [DateTime]::UtcNow.AddSeconds(30)
    while ([DateTime]::UtcNow -lt $deadline -and -not $server.HasExited) {
        try {
            $null = Invoke-RestMethod -Uri "$endpoint/api/version" -TimeoutSec 2 -UseBasicParsing
            $ready = $true
            break
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ready -or $server.HasExited) {
        throw "Ollama не запустилась. Журнал: $serverLog"
    }

    & $uv run --no-project --with-requirements (Join-Path $PSScriptRoot 'requirements.txt') `
        python -B (Join-Path $PSScriptRoot 'dataset.py') @pipelineArgs --provider ollama --ollama-url $endpoint
    $exitCode = $LASTEXITCODE
} finally {
    if ($ready -and -not $server.HasExited) {
        try {
            $loadedModels = (Invoke-RestMethod -Uri "$endpoint/api/ps" -TimeoutSec 2 -UseBasicParsing).models
            foreach ($model in $loadedModels) {
                if ($model.size -gt 0) {
                    $gpuPercent = [math]::Round(100 * $model.size_vram / $model.size)
                    Write-Host "$($model.name): $gpuPercent% памяти модели на GPU"
                }
                $body = @{model = $model.name; keep_alive = 0} | ConvertTo-Json
                $null = Invoke-RestMethod -Uri "$endpoint/api/generate" -Method Post -ContentType 'application/json' `
                    -Body $body -TimeoutSec 3 -UseBasicParsing
            }
        } catch {
            Write-Warning "Не удалось получить статистику или выгрузить модель. Журнал: $serverLog"
        }
    }
    if (-not $server.HasExited) {
        Stop-Process -InputObject $server -ErrorAction SilentlyContinue
    }
}
exit $exitCode
