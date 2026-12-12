#requires -RunAsAdministrator
<#
  Revert the AC keep-awake changes back to the values captured on 2026-11-25.

  Original AC values (from powercfg_backup_20261125_before_apply.txt):
    turn off display   : 7200 s (2 h)
    sleep              : 7200 s (2 h)
    hibernate          : 7200 s (2 h)
    turn off hard disk : 1200 s (20 min)
    lid close action   : 0 (do nothing)   <- unchanged, was already 0
    screen saver       : was inactive in practice (no SCRNSAVE.EXE, empty timeout)

  Run elevated:
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File <this file>
#>

$ErrorActionPreference = 'Continue'
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { Write-Host 'ABORT: run this elevated.'; exit 2 }

$null = powercfg /change monitor-timeout-ac   7200 2>&1
$null = powercfg /change standby-timeout-ac   7200 2>&1
$null = powercfg /change hibernate-timeout-ac 7200 2>&1
$null = powercfg /change disk-timeout-ac      1200 2>&1

$items = @(
    @{ Sub = '7516b95f-f776-4464-8c53-06167f40cc99'; Set = '3c0bc021-c8a8-4e07-a973-6b14cbcb2b7e'; Val = 7200 },
    @{ Sub = '238c9fa8-0aad-41ed-83f4-97be242c8f20'; Set = '29f6c1db-86da-48c5-9fdb-f2b67b1f44da'; Val = 7200 },
    @{ Sub = '238c9fa8-0aad-41ed-83f4-97be242c8f20'; Set = '9d7815a6-7ee4-497e-8888-515a05f02364'; Val = 7200 },
    @{ Sub = '0012ee47-9041-4b5d-9b77-535fba8b1442'; Set = '6738e2c4-e8a5-4a42-b16a-e040e769756e'; Val = 1200 }
)
foreach ($i in $items) {
    $null = powercfg /setacvalueindex SCHEME_CURRENT $i.Sub $i.Set $i.Val 2>&1
}
$null = powercfg /setactive SCHEME_CURRENT 2>&1

Set-ItemProperty -Path 'HKCU:\Control Panel\Desktop' -Name 'ScreenSaveActive' -Value '1'

Write-Host 'Reverted to the 2026-11-25 baseline (AC: display 2h / sleep 2h / hibernate 2h / disk 20min).'
exit 0
