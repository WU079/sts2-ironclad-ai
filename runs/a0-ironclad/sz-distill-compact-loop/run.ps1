param(
    [ValidateSet(0, 10)]
    [int]$Asc = 10,
    [ValidateSet('cf_4mb', 'ultra_2mb')]
    [string[]]$Tags = @('cf_4mb')
)
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$ErrorActionPreference = 'Stop'
$env:STS2_GAME_VERSION = 'v0.115.0'
$env:DOTNET_ReadyToRun = '0'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'

$dir = 'runs/a0-ironclad/sz-distill-compact-loop'
$worker = 'spire-zero/src/Sts2Ai.SimWorker/bin/Release/net9.0/Sts2Ai.SimWorker.dll'
$dotnet = if (Test-Path '.local/dotnet/dotnet.exe') { '.local/dotnet/dotnet.exe' } else { (Get-Command dotnet -CommandType Application).Source }
if (!(Test-Path -LiteralPath $worker)) { throw "Build $worker before running the evaluation." }

$catalog = @{
    cf_4mb    = @{ C = "$dir/c-sz-tiny-a0a10.json.gz"; F = "$dir/f-sz-tiny-a0a10.json.gz"; V = "$dir/v-sz-tiny-a0a10-cf.json.gz" }
    ultra_2mb = @{ C = "$dir/c-sz-ultra-loop.json.gz"; F = "$dir/f-sz-ultra-loop.json.gz"; V = "$dir/v-sz-ultra-loop.json.gz" }
}

$seedFile = if ($Asc -eq 0) { "$dir/seeds-a0-127.txt" } else { "$dir/seeds-a10-128.txt" }
$seeds = Get-Content -LiteralPath $seedFile
$total = $seeds.Count
$perShard = [int][Math]::Ceiling($total / 4.0)

foreach ($tag in $Tags) {
    $cfg = $catalog[$tag]
    foreach ($k in @('C','F','V')) {
        if (!(Test-Path -LiteralPath $cfg[$k])) { throw "Missing $($cfg[$k])" }
    }
    $runTag = "${tag}_a${Asc}"
    if (Get-ChildItem -Path "$dir/$runTag-?-records.jsonl" -ErrorAction SilentlyContinue) {
        throw "$runTag records already exist in $dir"
    }
    $procs = @()
    for ($i = 0; $i -lt 4; $i++) {
        $start = $i * $perShard
        $cnt = [Math]::Min($perShard, $total - $start)
        if ($cnt -le 0) { continue }
        $prefix = "$dir/$runTag-$i"
        $invokeArgs = @(
            $worker, 'run', '--character', 'Ironclad', '--asc', "$Asc", '--policy', 'pimc',
            '--combat-net', $cfg.C, '--f-net', $cfg.F,
            '--worlds', '4', '--nodes', '180',
            '--macro', 'l0', '--value', $cfg.V,
            '--seeds', $seedFile, '--start', "$start", '--n', "$cnt",
            '--records', "$prefix-records.jsonl"
        )
        $p = Start-Process -FilePath $dotnet -ArgumentList $invokeArgs -PassThru -WindowStyle Hidden -RedirectStandardOutput "$prefix-out.txt" -RedirectStandardError "$prefix-err.txt"
        $null = $p.Handle
        $procs += $p
        Write-Host "$runTag shard $i pid $($p.Id) (start=$start, n=$cnt)"
    }
    foreach ($p in $procs) {
        $p.WaitForExit()
        if ($p.ExitCode -ne 0) { Write-Host "WARNING: shard pid $($p.Id) exited $($p.ExitCode)" }
    }
    $records = @(Get-Content "$dir/$runTag-?-records.jsonl" | ForEach-Object { $_ | ConvertFrom-Json })
    $won = @($records | Where-Object { $_.outcome -eq 'won' }).Count
    $fail = @($records | Where-Object { $_.failure -or $_.outcome -eq 'failed' }).Count
    Write-Host "$runTag : $won / $($records.Count) won (failed=$fail)"
}
