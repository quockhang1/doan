param(
    [string]$PiUser = "rasp",
    [string]$PiIP = "172.20.10.13",
    [string]$PiDir = "~/Robot",
    [switch]$RestartServer
)

$ErrorActionPreference = "Stop"

Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "  DAY CODE ROBOT KHO MINI QUA RASPBERRY PI           " -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "Target: $PiUser@$PiIP`:$PiDir" -ForegroundColor Yellow

$ArchiveName = "_robot_deploy_tmp.tar.gz"
$ItemsToPush = @(
    "app.py",
    "robot_web_control.py",
    "test_pi_hardware.py",
    "test_camera_ultrasonic.py",
    "robot",
    "backend",
    "static",
    "templates"
)

# 1. Nen code sach (bo qua __pycache__ va *.pyc)
Write-Host "`n[1/3] Dang dong goi code (bo qua __pycache__)..." -ForegroundColor Cyan
if (Test-Path $ArchiveName) { Remove-Item $ArchiveName -Force }
& tar --exclude="__pycache__" --exclude="*.pyc" -czf $ArchiveName @ItemsToPush
if ($LASTEXITCODE -ne 0) {
    throw "Loi dong goi file bang tar!"
}

try {
    # 2. Day 1 file nen duy nhat qua Raspberry Pi
    Write-Host "[2/3] Dang gui code len $PiUser@$PiIP (nhap mat khau Pi neu duoc hoi)..." -ForegroundColor Cyan
    & scp $ArchiveName "$PiUser@$PiIP`:/tmp/$ArchiveName"
    if ($LASTEXITCODE -ne 0) {
        throw "Loi SCP! Kiem tra lai IP ($PiIP), user ($PiUser) hoac ket noi mang."
    }

    # 3. Giai nen vao thu muc $PiDir tren Pi va xoa file tam
    Write-Host "[3/3] Dang giai nen vao $PiDir tren Raspberry Pi..." -ForegroundColor Cyan
    $RemoteCmd = "mkdir -p $PiDir && tar --warning=no-unknown-keyword -xzf /tmp/$ArchiveName -C $PiDir && rm -f /tmp/$ArchiveName $PiDir/robot/models/yolov8n.onnx"
    if ($RestartServer) {
        # Dung [p]ython3 de pkill -f KHONG tu giet chinh phien SSH nay!
        $RemoteCmd += " && (pkill -f '[p]ython3 app.py' || true) && sleep 1 && cd $PiDir && nohup python3 app.py </dev/null > robot.log 2>&1 &"
    }
    & ssh "$PiUser@$PiIP" $RemoteCmd
    if ($LASTEXITCODE -ne 0) {
        throw "Loi giai nen tren Raspberry Pi!"
    }
}
finally {
    if (Test-Path $ArchiveName) { Remove-Item $ArchiveName -Force }
}

Write-Host "`n[OK] Da cap nhat xong toan bo code len Raspberry Pi!" -ForegroundColor Green
if ($RestartServer) {
    Write-Host "Server da duoc khoi dong lai nen (xem log: ssh $PiUser@$PiIP `"tail -f $PiDir/robot.log`")." -ForegroundColor Cyan
} else {
    Write-Host "Chay lenh sau de khoi dong lai server tren Pi:" -ForegroundColor Cyan
    Write-Host "  ssh $PiUser@$PiIP `"pkill -f '[p]ython3 app.py' || true; cd $PiDir && python3 app.py`"" -ForegroundColor White
}
