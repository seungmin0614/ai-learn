param(
    [int]$CacheSeconds = 60
)

$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# Read optional JSON payload piped from agy CLI on stdin
$stdinText = ''
try {
    if ([Console]::IsInputRedirected) {
        $stdinText = [Console]::In.ReadToEnd()
    }
} catch {}

$state = $null
if ($stdinText -and $stdinText.Trim().StartsWith('{')) {
    try { $state = $stdinText | ConvertFrom-Json } catch {}
}

$modelName = ''
if ($state -and $state.model -and $state.model.display_name) {
    $modelName = [string]$state.model.display_name
}

# Cache agy usage --json so frequent statusline redraws stay fast
$cachePath = Join-Path $env:TEMP 'agy-usage-cache.json'
$usageJson = $null

$cacheFresh = $false
if (Test-Path $cachePath) {
    $age = (Get-Date) - (Get-Item $cachePath).LastWriteTime
    if ($age.TotalSeconds -lt $CacheSeconds) {
        $cacheFresh = $true
    }
}

if (-not $cacheFresh) {
    $fresh = & agy usage --json 2>$null | Out-String
    if ($fresh -and $fresh.Trim().StartsWith('{')) {
        $fresh | Set-Content -Path $cachePath -Encoding UTF8
        $usageJson = $fresh
    }
}

if (-not $usageJson -and (Test-Path $cachePath)) {
    $usageJson = Get-Content -Path $cachePath -Raw -Encoding UTF8
}

$parts = @()
if ($modelName) {
    $parts += $modelName
}

if ($usageJson) {
    $data = $null
    try { $data = $usageJson | ConvertFrom-Json } catch {}

    $groups = $data.command.data.groups
    if ($groups -and $groups.Count -gt 0) {
        # Prefer the group matching the active model if description mentions it
        $selected = $groups[0]
        if ($modelName) {
            foreach ($g in $groups) {
                if ($g.description -and $g.description -like "*$modelName*") {
                    $selected = $g
                    break
                }
            }
        }

        $now = [DateTimeOffset]::UtcNow
        foreach ($b in $selected.buckets) {
            $label = if ($b.window -eq '5h' -or $b.id -like '*5h*') {
                '5h'
            } elseif ($b.window -eq 'weekly' -or $b.id -like '*weekly*') {
                '7d'
            } elseif ($b.window) {
                [string]$b.window
            } else {
                [string]$b.id
            }

            $pct = [math]::Round([double]$b.remaining_fraction * 100)
            $resetStr = ''
            if ($b.reset_time) {
                try {
                    $resetAt = [DateTimeOffset]::Parse([string]$b.reset_time)
                    $span = $resetAt - $now
                    if ($span.TotalSeconds -le 0) {
                        $resetStr = 'now'
                    } elseif ($span.TotalDays -ge 1) {
                        $resetStr = '{0}d{1}h' -f [int][math]::Floor($span.TotalDays), $span.Hours
                    } elseif ($span.TotalHours -ge 1) {
                        $resetStr = '{0}h{1}m' -f [int][math]::Floor($span.TotalHours), $span.Minutes
                    } else {
                        $resetStr = '{0}m' -f [int][math]::Ceiling($span.TotalMinutes)
                    }
                } catch {}
            }

            if ($resetStr) {
                $parts += ('{0} {1}% ({2})' -f $label, $pct, $resetStr)
            } else {
                $parts += ('{0} {1}%' -f $label, $pct)
            }
        }
    }
}

if ($parts.Count -eq 0) {
    Write-Output 'usage unavailable'
} else {
    Write-Output ($parts -join ' | ')
}
