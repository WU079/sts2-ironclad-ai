param([Parameter(Mandatory=$true)][ValidateSet('control','loop','light')][string[]]$Tags)
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$ErrorActionPreference = 'Stop'
$env:STS2_GAME_VERSION = 'v0.115.0'
$env:DOTNET_ReadyToRun = '0'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='2'
$run='runs/a0-ironclad'
$dir="$run/loop-paired-115-32"
$worker='spire-zero/src/Sts2Ai.SimWorker/bin/Release/net9.0/Sts2Ai.SimWorker.dll'
$dotnet = if (Test-Path '.local/dotnet/dotnet.exe') { '.local/dotnet/dotnet.exe' } else { (Get-Command dotnet -CommandType Application).Source }
if (!(Test-Path -LiteralPath $worker)) { throw "Build $worker before running the evaluation." }

$nets=@{
    control="$run/deploy-2177/c-ours-2177-reg.json.gz"
    loop="$run/loop-pilot-115/c-loop-115.json.gz"
    light="$dir/c-loop-light-115.json.gz"
}
$seeds=Get-Content -LiteralPath "$dir/seeds.txt"
if ($seeds.Count -ne 32 -or ($seeds | Sort-Object -Unique).Count -ne 32) { throw 'Expected 32 unique seeds' }
foreach ($tag in $Tags) {
    $combat=$nets[$tag]
    if (!(Test-Path -LiteralPath $combat)) {throw "Missing $combat"}
    if (Get-ChildItem -Path "$dir/$tag-*-records.jsonl") { throw "$tag records already exist" }
    $procs = @()
    for ($i=0; $i -lt 4; $i++) {
        $prefix = "$dir/$tag-$i"
        $invokeArgs = @(
            $worker, 'run', '--character', 'Ironclad', '--asc','0', '--policy','pimc',
            '--combat-net', $combat, '--f-net', "$run/deploy-2177/f-ours-2177.json.gz",
            '--worlds','4','--nodes','180','--workers','4','--macro','l0','--value',"$run/v-ours-r2c-mix2177.json",
            '--reward-heuristic','--low-hp-upgrade-penalty','0.15','--seeds',"$dir/seeds.txt",
            '--start', "$($i * 8)", '--n','8','--records',"$prefix-records.jsonl"
        )
        $p = Start-Process -FilePath $dotnet -ArgumentList $invokeArgs -PassThru -WindowStyle Hidden -RedirectStandardOutput "$prefix-out.txt" -RedirectStandardError "$prefix-err.txt"
        $procs += $p
        Write-Host "$tag $i pid $($p.Id)"
    }
    foreach ($p in $procs) { $p.WaitForExit() }
    foreach ($p in $procs) { if ($p.ExitCode -ne 0) {throw "Shard $($p.Id) exited $($p.ExitCode)"} }
    $records=@(Get-Content "$dir/$tag-*-records.jsonl" | ForEach-Object { $_ | ConvertFrom-Json })
    if ($records.Count -ne 32 -or @($records | Where-Object { $_.failure -or $_.game_errors -or $_.outcome -notin 'lost','won' }).Count) {throw "$tag incomplete"}
    Write-Host "$tag $(@($records | Where-Object outcome -eq 'won').Count) / 32"
}
