#requires -RunAsAdministrator
<#
  Keep this laptop awake while on AC power (plugged in), so SunLogin/AweSun
  remote control can connect at any time.

  Only AC (plugged-in) values are changed. DC (battery) values are left alone.

  Changed:
    - Turn off display      : never
    - Sleep                 : never
    - Hibernate             : never
    - Unattended sleep      : never
    - Hard disk idle off    : never
    - Console lock display  : never
    - Lid close action      : do nothing
    - Screen saver          : disabled (current user)

  Run elevated:
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File <this file>
#>

$ErrorActionPreference = 'Continue'
$log = 'D:\model\fabPM\offline_results\powercfg_apply_20261125.log'
if (Test-Path $log) { Remove-Item $log -Force }

function Log([string]$m) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m
    Write-Host $line
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
Log "elevated  = $isAdmin"
Log "user      = $([Security.Principal.WindowsIdentity]::GetCurrent().Name)"
if (-not $isAdmin) { Log 'ABORT: not elevated'; exit 2 }

# ---------- backup ----------
$bak = 'D:\model\fabPM\offline_results\powercfg_backup_20261125_before_apply.txt'
powercfg /q SCHEME_CURRENT | Out-File -FilePath $bak -Encoding UTF8
Log "backup    -> $bak"

# ---------- 1) powercfg /change (AC timeouts -> 0 = never) ----------
foreach ($name in @('monitor-timeout-ac', 'standby-timeout-ac', 'hibernate-timeout-ac', 'disk-timeout-ac')) {
    $null = powercfg /change $name 0 2>&1
    Log ("change {0,-22} = 0   rc={1}" -f $name, $LASTEXITCODE)
}

# ---------- 2) powercfg /setacvalueindex ----------
$items = @(
    @{ Sub = '7516b95f-f776-4464-8c53-06167f40cc99'; Set = '3c0bc021-c8a8-4e07-a973-6b14cbcb2b7e'; Val = 0; Name = 'VIDEOIDLE' },
    @{ Sub = '7516b95f-f776-4464-8c53-06167f40cc99'; Set = '0e796bdb-100d-47d6-a2d5-f7d2daa51f51'; Val = 0; Name = 'CONSOLELOCK' },
    @{ Sub = '238c9fa8-0aad-41ed-83f4-97be242c8f20'; Set = '29f6c1db-86da-48c5-9fdb-f2b67b1f44da'; Val = 0; Name = 'STANDBYIDLE' },
    @{ Sub = '238c9fa8-0aad-41ed-83f4-97be242c8f20'; Set = '9d7815a6-7ee4-497e-8888-515a05f02364'; Val = 0; Name = 'HIBERNATEIDLE' },
    @{ Sub = '238c9fa8-0aad-41ed-83f4-97be242c8f20'; Set = '7bc4a2f9-d8fc-4469-b07b-33eb785aaca0'; Val = 0; Name = 'UNATTENDSLEEP' },
    @{ Sub = '0012ee47-9041-4b5d-9b77-535fba8b1442'; Set = '6738e2c4-e8a5-4a42-b16a-e040e769756e'; Val = 0; Name = 'DISKIDLE' },
    @{ Sub = '4f971e89-eebd-4455-a8de-9e59040e7347'; Set = '5ca83367-6e45-459f-a27b-476b1d01c936'; Val = 0; Name = 'LIDACTION' }
)
foreach ($i in $items) {
    $null = powercfg /setacvalueindex SCHEME_CURRENT $i.Sub $i.Set $i.Val 2>&1
    Log ("setac  {0,-16} = {1}   rc={2}" -f $i.Name, $i.Val, $LASTEXITCODE)
}

# ---------- 3) apply ----------
$null = powercfg /setactive SCHEME_CURRENT 2>&1
Log "setactive SCHEME_CURRENT   rc=$LASTEXITCODE"

# ---------- 4) screen saver (current user) ----------
$desk = 'HKCU:\Control Panel\Desktop'
try {
    Set-ItemProperty -Path $desk -Name 'ScreenSaveActive'    -Value '0' -ErrorAction Stop
    Set-ItemProperty -Path $desk -Name 'ScreenSaveTimeOut'   -Value '0' -ErrorAction Stop
    Set-ItemProperty -Path $desk -Name 'ScreenSaverIsSecure' -Value '0' -ErrorAction Stop
    Log 'screensaver: disabled (ScreenSaveActive=0, TimeOut=0)'
} catch {
    Log "screensaver FAILED: $($_.Exception.Message)"
}

# ---------- 5) verify ----------
Log '--- verify AC indexes ---'
$report = @(
    @{ Name = 'VIDEOIDLE  '; Sub = '7516b95f-f776-4464-8c53-06167f40cc99'; Set = '3c0bc021-c8a8-4e07-a973-6b14cbcb2b7e' },
    @{ Name = 'STANDBYIDLE'; Sub = '238c9fa8-0aad-41ed-83f4-97be242c8f20'; Set = '29f6c1db-86da-48c5-9fdb-f2b67b1f44da' },
    @{ Name = 'HIBERNATE  '; Sub = '238c9fa8-0aad-41ed-83f4-97be242c8f20'; Set = '9d7815a6-7ee4-497e-8888-515a05f02364' },
    @{ Name = 'UNATTEND   '; Sub = '238c9fa8-0aad-41ed-83f4-97be242c8f20'; Set = '7bc4a2f9-d8fc-4469-b07b-33eb785aaca0' },
    @{ Name = 'LIDACTION  '; Sub = '4f971e89-eebd-4455-a8de-9e59040e7347'; Set = '5ca83367-6e45-459f-a27b-476b1d01c936' }
)
foreach ($r in $report) {
    $txt = (powercfg /q SCHEME_CURRENT $r.Sub $r.Set 2>&1 | Out-String)
    # powercfg prints, in order: min / max / increment (when present), then AC index, then DC index.
    # So the last two 0x values are always AC and DC.
    $vals = @([regex]::Matches($txt, '0x([0-9a-fA-F]+)') | ForEach-Object { [Convert]::ToInt32($_.Groups[1].Value, 16) })
    $ac = if ($vals.Count -ge 2) { $vals[$vals.Count - 2] } elseif ($vals.Count -eq 1) { $vals[0] } else { 'n/a' }
    $dc = if ($vals.Count -ge 2) { $vals[$vals.Count - 1] } else { 'n/a' }
    Log ("{0} AC = {1}   DC = {2}" -f $r.Name, $ac, $dc)
}

Log 'DONE'
exit 0
