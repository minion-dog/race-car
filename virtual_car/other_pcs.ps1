# Lets programs on other PCs drive the virtual car, as long as this window is open. Started by "Let Other PCs In.bat".
#
# The real car has the address 172.16.11.1, and every program looks for it there. This PC gets the same address on its own hotspot,
# and its firewall lets the commands (UDP 23458) and the camera (TCP 554) in there, nowhere else.
# Everything is taken back when Enter is pressed. If the window is closed in another way: a restart of Windows removes the address, and the next start of this file cleans up the rest.
#
#     other_pcs.ps1 -Show        only says what it would do, and changes nothing
param([switch]$Show)

$car = "172.16.11.1"
$name = "Virtual Car (simulation)"
$doors = @(@("UDP", 23458), @("TCP", 554))

function Find-Hotspot {
    # The adapter of the hotspot: Windows gives it 192.168.137.1. If somebody changed that, it is the Wi-Fi Direct adapter that is up
    $q = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -eq "192.168.137.1" } | Select-Object -First 1
    if ($q) { return $q }
    $up = @(Get-NetAdapter -IncludeHidden -ErrorAction SilentlyContinue | Where-Object { $_.InterfaceDescription -like "*Wi-Fi Direct Virtual Adapter*" -and $_.Status -eq "Up" } | ForEach-Object { $_.ifIndex })
    Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $up -contains $_.InterfaceIndex -and $_.IPAddress -notlike "169.254.*" -and $_.IPAddress -ne $car } | Select-Object -First 1
}

function Remove-Everything($spot) {
    Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    if ($spot) {
        Get-NetIPAddress -AddressFamily IPv4 -InterfaceIndex $spot.InterfaceIndex -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -eq $car } | Remove-NetIPAddress -Confirm:$false
    }
}

$Host.UI.RawUI.WindowTitle = "Let other PCs in (virtual car)"
$spot = Find-Hotspot
if (-not $spot) {
    Write-Host "The hotspot of this PC is off." -ForegroundColor Yellow
    Write-Host "Turn it on: Settings, Network & internet, Mobile hotspot. Then start this file again."
    if (-not $Show) { Remove-Everything $null; Read-Host "Nothing was changed. Press Enter" | Out-Null }
    exit 1
}
if ($Show) {
    Write-Host ("It would give the address {0} to the adapter {1} (now {2})," -f $car, $spot.InterfaceAlias, $spot.IPAddress)
    foreach ($q in $doors) { Write-Host ("and open {0} port {1} there." -f $q[0], $q[1]) }
    exit 0
}
try {
    Remove-Everything $spot
    # ActiveStore: it is not kept over a restart
    New-NetIPAddress -InterfaceIndex $spot.InterfaceIndex -IPAddress $car -PrefixLength 24 -SkipAsSource $true -PolicyStore ActiveStore -ErrorAction Stop | Out-Null
    foreach ($q in $doors) {
        New-NetFirewallRule -DisplayName $name -Direction Inbound -Action Allow -Protocol $q[0] -LocalPort $q[1] -InterfaceAlias $spot.InterfaceAlias -RemoteAddress LocalSubnet -ErrorAction Stop | Out-Null
    }
    Write-Host ""
    Write-Host "OPEN. Other PCs can drive now." -ForegroundColor Green
    Write-Host "1. Here: start Virtual Car, and choose Another PC as the driver of a car."
    Write-Host "2. There: join the hotspot of this PC, then start the race program as at the real car."
    Write-Host ""
    Write-Host "While this window is open, do not drive the real car from this PC: its address points to the virtual one." -ForegroundColor Yellow
    Read-Host "Press Enter when you are done. Then everything is taken back" | Out-Null
}
catch {
    Write-Host ("It did not work: {0}" -f $_.Exception.Message) -ForegroundColor Yellow
    Read-Host "Everything is taken back. Press Enter" | Out-Null
}
finally {
    Remove-Everything $spot
}
