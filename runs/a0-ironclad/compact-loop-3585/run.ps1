param(
    [ValidateSet('incumbent','c3585','c3585_f3585','trio','trio_noheur')]
    [string[]]$Tags = @('incumbent','trio','trio_noheur')
)
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$ErrorActionPreference = 'Stop'
$env:STS2_GAME_VERSION = 'v0.115.0'
$env:DOTNET_ReadyToRun = '0'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'

$run = 'runs/a0-ironclad'
$dir = "$run/compact-loop-3585"
$worker = 'spire-zero/src/Sts2Ai.SimWorker/bin/Release/net9.0/Sts2Ai.SimWorker.dll'
$dotnet = if (Test-Path '.local/dotnet/dotnet.exe') { '.local/dotnet/dotnet.exe' } else { (Get-Command dotnet -CommandType Application).Source }
if (!(Test-Path -LiteralPath $worker)) { throw "Build $worker before running the evaluation." }

$catalog = @{
    incumbent   = @{ C = "$run/deploy-2177/c-ours-2177-reg.json.gz"; F = "$run/deploy-2177/f-ours-2177.json.gz"; V = "$run/v-ours-r2c-mix2177.json"; Heur = $true }
    c3585       = @{ C = "$dir/c-compact-loop-3585.json.gz"; F = "$run/deploy-2177/f-ours-2177.json.gz"; V = "$run/v-ours-r2c-mix2177.json"; Heur = $true }
    c3585_f3585 = @{ C = "$dir/c-compact-loop-3585.json.gz"; F = "$dir/f-compact-loop-3585.json.gz"; V = "$run/v-ours-r2c-mix2177.json"; Heur = $true }
    trio        = @{ C = "$dir/c-compact-loop-3585.json.gz"; F = "$dir/f-compact-loop-3585.json.gz"; V = "$dir/v-distill-loop-3585.json.gz"; Heur = $true }
    trio_noheur = @{ C = "$dir/c-compact-loop-3585.json.gz"; F = "$dir/f-compact-loop-3585.json.gz"; V = "$dir/v-distill-loop-3585.json.gz"; Heur = $false }
}

$seeds = Get-Content -LiteralPath "$dir/seeds.txt"
if ($seeds.Count -ne 128 -or ($seeds | Sort-Object -Unique).Count -ne 128) { throw 'Expected 128 unique seeds' }

foreach ($tag in $Tags) {
    $cfg = $catalog[$tag]
    foreach ($k in @('C','F','V')) {
        if (!(Test-Path -LiteralPath $cfg[$k])) { throw "Missing $($cfg[$k])" }
    }
    if (Get-ChildItem -Path "$dir/$tag-[0-9]-records.jsonl" -ErrorAction SilentlyContinue) {
        throw "$tag records already exist in $dir"
    }
    $procs = @()
    for ($i = 0; $i -lt 4; $i++) {
        $prefix = "$dir/$tag-$i"
        $invokeArgs = @(
            $worker, 'run', '--character', 'Ironclad', '--asc', '0', '--policy', 'pimc',
            '--combat-net', $cfg.C, '--f-net', $cfg.F,
            '--worlds', '4', '--nodes', '180',
            '--macro', 'l0', '--value', $cfg.V,
            '--low-hp-upgrade-penalty', '0.15',
            '--seeds', "$dir/seeds.txt",
            '--start', "$($i * 32)", '--n', '32',
            '--records', "$prefix-records.jsonl"
        )
        if ($cfg.Heur) { $invokeArgs += '--reward-heuristic' }
        $p = Start-Process -FilePath $dotnet -ArgumentList $invokeArgs -PassThru -WindowStyle Hidden -RedirectStandardOutput "$prefix-out.txt" -RedirectStandardError "$prefix-err.txt"
        $null = $p.Handle
        $procs += $p
        Write-Host "$tag shard $i pid $($p.Id)"
    }
    foreach ($p in $procs) {
        $p.WaitForExit()
        if ($p.ExitCode -ne 0) {
            Write-Host "WARNING: shard pid $($p.Id) exited $($p.ExitCode) (checking record count)"
        }
    }
    $records = @(Get-Content "$dir/$tag-[0-9]-records.jsonl" | ForEach-Object { $_ | ConvertFrom-Json })
    if ($records.Count -ne 128) { throw "$tag incomplete ($($records.Count) / 128)" }
    $won = @($records | Where-Object { $_.outcome -eq 'won' }).Count
    $fail = @($records | Where-Object { $_.failure -or $_.outcome -eq 'failed' }).Count
    Write-Host "$tag $won / 128 (failed=$fail)"
}
