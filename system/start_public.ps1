# 一键启动：本地 Streamlit 服务 + 公网隧道（serveo，免注册）
# 用法：在 PowerShell 里执行  D:\m\PythonProject3\system\start_public.ps1
# 结束后会打印公网链接，任何人用浏览器打开即可试用（电脑需开着）

$ErrorActionPreference = "Continue"
$root = "D:\m\PythonProject3"
$py   = "C:\Users\ZLR\.conda\envs\tomato\Scripts\streamlit.exe"
$ssh  = "C:\Windows\System32\OpenSSH\ssh.exe"
$port = 8501

Set-Location $root

# 1) 服务没起就起来
$up = $false
try { (Invoke-WebRequest "http://localhost:$port/_stcore/health" -UseBasicParsing -TimeoutSec 5) | Out-Null; $up = $true } catch {}
if (-not $up) {
    Write-Host "启动 Streamlit 服务 ..." -ForegroundColor Cyan
    Start-Process -FilePath $py `
        -ArgumentList "run","system\app.py","--server.headless","true","--server.address","0.0.0.0","--server.port","$port","--browser.gatherUsageStats","false" `
        -WorkingDirectory $root -WindowStyle Hidden `
        -RedirectStandardOutput "system\app_out.log" -RedirectStandardError "system\app_err.log"
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep 2
        try { (Invoke-WebRequest "http://localhost:$port/_stcore/health" -UseBasicParsing -TimeoutSec 3) | Out-Null; $up = $true; break } catch {}
    }
}
if (-not $up) { Write-Host "服务启动失败，看 system\app_err.log" -ForegroundColor Red; exit 1 }
Write-Host "本地服务正常：http://localhost:$port" -ForegroundColor Green

# 2) 清掉旧隧道，建新隧道
Get-Process ssh -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep 2
Remove-Item system\public.log,system\public.err -ErrorAction SilentlyContinue
Start-Process -FilePath $ssh `
    -ArgumentList "-R","80:127.0.0.1:$port","serveo.net","-o","StrictHostKeyChecking=no","-o","UserKnownHostsFile=NUL","-o","ServerAliveInterval=30","-o","AddressFamily=inet" `
    -WindowStyle Hidden -RedirectStandardOutput "system\public.log" -RedirectStandardError "system\public.err"

# 3) 从日志里抓公网地址
$url = $null
for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep 2
    $txt = Get-Content system\public.log -Raw -ErrorAction SilentlyContinue
    if ($txt -and $txt -match "https://[a-z0-9\-]+\.serveousercontent\.com") { $url = $matches[0]; break }
}
if (-not $url) { Write-Host "隧道没拿到地址，看 system\public.log / public.err" -ForegroundColor Red; exit 1 }

$url | Set-Content system\public_url.txt -Encoding utf8
Write-Host ""
Write-Host "公网链接：$url" -ForegroundColor Yellow
Write-Host "把它发给同学/老师，浏览器直接打开即可。" -ForegroundColor Gray
Write-Host "注意：关电脑、断网、睡眠后链接失效，重新跑本脚本会生成新链接。" -ForegroundColor DarkGray
