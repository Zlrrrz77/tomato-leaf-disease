# 提交助手：把组员发来的代码按“组员本人”身份提交
#
# 用法（在项目根目录打开 PowerShell）：
#   .\commit_by.ps1 -Who 张三 -Email zhangsan@example.com -Dir algo -Msg "加入CBAM与FocalLoss" -Files "algo/model_algo.py","algo/train_algo.py"
#
# 作用：把指定文件按 张三 的姓名和邮箱提交，git 记录里作者显示为组员本人，
#       而不是你的账号。这样答辩时 git log 能直接看出分工。

param(
    [Parameter(Mandatory=$true)][string]$Who,
    [Parameter(Mandatory=$true)][string]$Email,
    [Parameter(Mandatory=$true)][ValidateSet("algo","data","system","docs")][string]$Dir,
    [Parameter(Mandatory=$true)][string]$Msg,
    [string[]]$Files
)

$git = "D:\m\tools\MinGit\cmd\git.exe"
if (-not (Test-Path $git)) { $git = "git" }

if (-not $Files -or $Files.Count -eq 0) {
    # 未指定文件时，提交该模块目录下全部改动
    & $git add $Dir
} else {
    foreach ($f in $Files) { & $git add $f }
}

$fullMsg = "$Msg`n`n作者: $Who（$Dir 模块）"
& $git commit --author="$Who <$Email>" -m $fullMsg

Write-Host ""
Write-Host "已提交，作者：$Who <$Email>" -ForegroundColor Green
& $git log -1 --pretty=format:"%h  %an <%ae>  %s"
Write-Host ""
