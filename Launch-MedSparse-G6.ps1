# Launch a g6e.xlarge (1x NVIDIA L40S) in us-east-1 (N. Virginia) with a 2 TB gp3 data volume
# provisioned to the instance's maximum EBS throughput/IOPS, plus the free 250 GB local NVMe instance store.
#   /data    -> 2 TB EBS gp3 (persistent, survives stop/start)
#   /scratch -> 250 GB local NVMe instance store (fastest; WIPED on every stop)
# Usage:  powershell -ExecutionPolicy Bypass -File .\Launch-MedSparse-G6e.ps1

# ---------------- settings ----------------
$Region  = "us-east-1"
$Type    = "g6.xlarge"
$KeyName = "medsparse-key"
$SgName  = "medsparse-ssh"
$Name    = "medsparse-l40s"
$DataGiB = 2000
$RootGiB = 100
$Az      = ""        # e.g. "us-east-1b" if you get InsufficientInstanceCapacity
$MaxPerf = $false    # $true = provision gp3 to the instance's max EBS rate (extra cost); $false = gp3 baseline 3000 IOPS / 125 MiB/s
$Restore = $true     # $true = if a "MedSparse AWS run backup" snapshot exists, restore /data from the newest one
# ------------------------------------------

# 1. Read the instance type's EBS limits and size the gp3 volume to match them (paying above them buys nothing)
$ebs = aws ec2 describe-instance-types --region $Region --instance-types $Type `
        --query "InstanceTypes[0].EbsInfo.EbsOptimizedInfo" --output json | ConvertFrom-Json
Write-Host "`n$Type EBS limits:" -ForegroundColor Cyan
$ebs | Format-List

if ($MaxPerf) {
    $Tput = [Math]::Min(2000, [int][Math]::Ceiling($ebs.MaximumThroughputInMBps * 1000000 / 1048576))  # MB/s -> MiB/s
    $Iops = [Math]::Min(80000, [int]$ebs.MaximumIops)
    $Iops = [Math]::Max($Iops, [int][Math]::Ceiling($Tput / 0.25))   # gp3 rule: 0.25 MiB/s per provisioned IOPS
} else {
    $Tput = 125; $Iops = 3000
}
Write-Host "gp3 data volume: $DataGiB GiB, $Iops IOPS, $Tput MiB/s" -ForegroundColor Cyan

# 2. Key pair (created once, private key saved to ~\.ssh)
$keyFile = "$HOME\.ssh\$KeyName.pem"
aws ec2 describe-key-pairs --region $Region --key-names $KeyName 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    New-Item -ItemType Directory -Force "$HOME\.ssh" | Out-Null
    if (Test-Path $keyFile) { Remove-Item -Force $keyFile }   # stale key from a deleted key pair
    aws ec2 create-key-pair --region $Region --key-name $KeyName --key-type ed25519 `
        --query "KeyMaterial" --output text | Out-File -Encoding ascii $keyFile
    icacls $keyFile /inheritance:r /grant:r "$($env:USERNAME):(R)" | Out-Null
    Write-Host "Created key pair -> $keyFile" -ForegroundColor Green
}

# 3. Security group in the default VPC: SSH from your current public IP only
$myIp = (Invoke-RestMethod -Uri "https://checkip.amazonaws.com").Trim()
$vpc  = aws ec2 describe-vpcs --region $Region --filters Name=is-default,Values=true --query "Vpcs[0].VpcId" --output text
$sg   = aws ec2 describe-security-groups --region $Region --filters "Name=group-name,Values=$SgName" "Name=vpc-id,Values=$vpc" `
          --query "SecurityGroups[0].GroupId" --output text
if (-not $sg -or $sg -eq "None") {
    $sg = aws ec2 create-security-group --region $Region --group-name $SgName --vpc-id $vpc `
            --description "SSH for MedSparse training" --query GroupId --output text
    aws ec2 authorize-security-group-ingress --region $Region --group-id $sg --protocol tcp --port 22 --cidr "$myIp/32" | Out-Null
    Write-Host "Created security group $sg (SSH from $myIp)" -ForegroundColor Green
}

# 4. AMI: AWS Deep Learning Base AMI (Ubuntu 22.04, NVIDIA driver + CUDA preinstalled)
$ami = aws ssm get-parameter --region $Region `
        --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id `
        --query "Parameter.Value" --output text

# 5. Disks: 100 GB root + 2 TB gp3 data volume (kept if the instance is terminated)
$snap = $null
if ($Restore) {
    $snap = aws ec2 describe-snapshots --region $Region --owner-ids self `
              --filters "Name=description,Values=MedSparse AWS run backup" "Name=status,Values=completed" `
              --query "reverse(sort_by(Snapshots,&StartTime))[0].SnapshotId" --output text
    if ($snap -and $snap -ne "None") { Write-Host "Restoring /data from snapshot $snap" -ForegroundColor Green } else { $snap = $null }
}
$dataEbs = @{ VolumeSize = $DataGiB; VolumeType = "gp3"; Iops = $Iops; Throughput = $Tput; DeleteOnTermination = $false }
if ($snap) { $dataEbs.SnapshotId = $snap }
$bdm = @(
    @{ DeviceName = "/dev/sda1"; Ebs = @{ VolumeSize = $RootGiB; VolumeType = "gp3"; DeleteOnTermination = $true } },
    @{ DeviceName = "/dev/sdf";  Ebs = $dataEbs }
)
$bdmPath = "$env:TEMP\medsparse-bdm.json"
ConvertTo-Json -InputObject $bdm -Depth 5 | Set-Content -Encoding ascii $bdmPath

# 6. First-boot script: format (only if empty) and mount /data, mount local NVMe at /scratch on every boot
$userData = @'
#!/bin/bash
cat > /usr/local/bin/mount-disks.sh <<'EOF'
#!/bin/bash
DATA=$(lsblk -dbpno NAME,SIZE,MODEL | awk '/Elastic Block Store/ && $2 > 1000000000000 {print $1; exit}')
if [ -n "$DATA" ]; then
  blkid "$DATA" >/dev/null || mkfs.xfs -q "$DATA"
  mkdir -p /data; mountpoint -q /data || mount -o noatime "$DATA" /data
fi
LOCAL=$(lsblk -dpno NAME,MODEL | awk '/Instance Storage/ {print $1; exit}')
if [ -n "$LOCAL" ]; then
  blkid "$LOCAL" >/dev/null || mkfs.xfs -q -f "$LOCAL"
  mkdir -p /scratch; mountpoint -q /scratch || mount -o noatime "$LOCAL" /scratch
fi
chown ubuntu:ubuntu /data /scratch 2>/dev/null
EOF
chmod +x /usr/local/bin/mount-disks.sh
/usr/local/bin/mount-disks.sh
echo "@reboot root /usr/local/bin/mount-disks.sh" > /etc/cron.d/mount-disks
echo 'export HF_HOME=/scratch/hf' >> /home/ubuntu/.bashrc
'@
$udPath = "$env:TEMP\medsparse-userdata.sh"
[IO.File]::WriteAllText($udPath, ($userData -replace "`r`n", "`n"))   # LF line endings, no BOM

# 7. Launch
$runArgs = @(
    "ec2", "run-instances", "--region", $Region,
    "--image-id", $ami, "--instance-type", $Type, "--count", "1",
    "--key-name", $KeyName, "--security-group-ids", $sg,
    "--block-device-mappings", "file://$bdmPath",
    "--user-data", "file://$udPath",
    "--ebs-optimized",
    "--metadata-options", "HttpTokens=required",
    "--tag-specifications",
        "ResourceType=instance,Tags=[{Key=Name,Value=$Name}]",
        "ResourceType=volume,Tags=[{Key=Name,Value=$Name}]",
    "--query", "Instances[0].InstanceId", "--output", "text"
)
if ($Az) { $runArgs += @("--placement", "AvailabilityZone=$Az") }

$id = aws @runArgs
if ($LASTEXITCODE -ne 0 -or -not $id) { Write-Host "Launch failed (see error above)." -ForegroundColor Red; exit 1 }
Write-Host "Launched $id, waiting for it to run..." -ForegroundColor Green

aws ec2 wait instance-running --region $Region --instance-ids $id
$ip = aws ec2 describe-instances --region $Region --instance-ids $id `
        --query "Reservations[0].Instances[0].PublicIpAddress" --output text

Write-Host "`nReady in ~2 minutes. Connect with:" -ForegroundColor Cyan
Write-Host "  ssh -i `"$keyFile`" ubuntu@$ip"
Write-Host "Check disks:  df -h /data /scratch ; nvidia-smi"
Write-Host "Stop (keeps /data, wipes /scratch):  aws ec2 stop-instances --region $Region --instance-ids $id"
