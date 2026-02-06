# Script to run all commands with logging and visualizations
# Usage: .\run_all.ps1

# Basic paths
$projectDir = "C:\Users\port\.vscode\EEG_BCI"
$logsDir = Join-Path $projectDir "logs"
$logFile = Join-Path $logsDir "output.log"

# Create logs folder if it doesn't exist
if (-not (Test-Path $logsDir)) {
    New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
    Write-Host "[OK] Created logs folder" -ForegroundColor Green
}

# دالة لطباعة وحفظ الرسالة
function LogMessage {
    param([string]$message, [string]$color = "White")
    
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $fullMessage = "[$timestamp] $message"
    
    Write-Host $fullMessage -ForegroundColor $color
    Add-Content -Path $logFile -Value $fullMessage -Encoding UTF8
}

# دالة لتشغيل الأوامر مع الـ logging
function RunCommand {
    param(
        [string]$stepNumber,
        [string]$stepName,
        [string]$command
    )
    
    $separator = "=" * 100
    LogMessage $separator
    LogMessage "⏳ الخطوة $stepNumber`: $stepName" "Cyan"
    LogMessage "🔧 الأمر: $command" "Yellow"
    LogMessage "⏰ البداية: $(Get-Date -Format 'HH:mm:ss')" "Cyan"
    LogMessage $separator
    
    $startTime = Get-Date
    
    try {
        # تشغيل الأمر وحفظ النتائج
        $output = Invoke-Expression $command 2>&1
        
        # كتابة النتائج في الـ log
        foreach ($line in $output) {
            Add-Content -Path $logFile -Value $line -Encoding UTF8
            Write-Host $line
        }
        
        $endTime = Get-Date
        $duration = ($endTime - $startTime).TotalSeconds
        
        LogMessage "" "White"
        LogMessage "✅ نجح" "Green"
        LogMessage "⏱️  المدة الزمنية: $duration ثانية" "Green"
        LogMessage "🏁 النهاية: $(Get-Date -Format 'HH:mm:ss')" "Green"
        LogMessage "" "White"
        
        return $true
    }
    catch {
        LogMessage "❌ خطأ: $_" "Red"
        return $false
    }
}

# البداية
Clear-Host
LogMessage "" "White"
LogMessage "╔" + ("═" * 98) + "╗" "Magenta"
LogMessage "║" + (" " * 98) + "║" "Magenta"
LogMessage "║$(' ' * 25)🚀 تشغيل Pipeline المشروع الكامل مع الرسوم البيانية $(' ' * 18)║" "Magenta"
LogMessage "║$(' ' * 98)║" "Magenta"
LogMessage "╚" + ("═" * 98) + "╝" "Magenta"
LogMessage "" "White"

# تتبع النتائج
$results = @()

# الخطوات الخمس
cd $projectDir

$results += @{
    name = "بناء البيانات (Build Dataset)"
    success = RunCommand "1/5" "بناء البيانات (Build Dataset)" "python preprocessing/build_dataset.py"
}

$results += @{
    name = "تدريب النموذج (Training)"
    success = RunCommand "2/5" "تدريب النموذج (Training)" "python main_train.py"
}

$results += @{
    name = "تقييم النموذج (Evaluation)"
    success = RunCommand "3/5" "تقييم النموذج (Evaluation)" "python realtime/evaluate_full_dataset.py"
}

$results += @{
    name = "محاكاة الاستدلال (Real-time Simulation)"
    success = RunCommand "4/5" "محاكاة الاستدلال بالوقت الحقيقي (Real-time Simulation)" "python realtime/realtime_simulation.py"
}

$results += @{
    name = "إنشاء الرسوم البيانية (Visualizations)"
    success = RunCommand "5/5" "إنشاء الرسوم البيانية الاحترافية" "python create_visualizations.py"
}

# ملخص النتائج
LogMessage "" "White"
LogMessage "=" * 100 "Magenta"
LogMessage "📊 ملخص النتائج النهائي" "Magenta"
LogMessage "=" * 100 "Magenta"

$successCount = 0
foreach ($result in $results) {
    $status = if ($result.success) { "✅"; $successCount++ } else { "❌" }
    $color = if ($result.success) { "Green" } else { "Red" }
    LogMessage "$status $($result.name)" $color
}

LogMessage "" "White"
LogMessage "🎯 النتائج: $successCount من 5 خطوات نجحت" "Cyan"

if ($successCount -eq 5) {
    LogMessage "🎉 تم تشغيل جميع الخطوات بنجاح!" "Green"
    LogMessage "" "Green"
    LogMessage "📊 تم إنشاء الرسوم البيانية في: plots/" "Green"
} else {
    LogMessage "⚠️  بعض الخطوات فشلت" "Yellow"
}

LogMessage "" "White"
LogMessage "=" * 100 "Magenta"
LogMessage "📄 تم حفظ السجل في: $logFile" "Cyan"
LogMessage "📁 الرسوم البيانية في: $(Join-Path $projectDir 'plots')" "Cyan"
LogMessage "=" * 100 "Magenta"
LogMessage "" "White"

# فتح المجلدات
Write-Host "`n📂 فتح المجلدات..." -ForegroundColor Green
Start-Sleep -Seconds 1

# فتح مجلد الرسوم البيانية
$plotsDir = Join-Path $projectDir "plots"
if (Test-Path $plotsDir) {
    Invoke-Item $plotsDir
}

# فتح ملف الـ log
Start-Sleep -Seconds 1
$notepadPlus = "C:\Program Files\Notepad++\notepad++.exe"
$vscode = "C:\Program Files\Microsoft VS Code\Code.exe"

if (Test-Path $notepadPlus) {
    & $notepadPlus $logFile
} elseif (Test-Path $vscode) {
    & $vscode $logFile
} else {
    & notepad $logFile
}
