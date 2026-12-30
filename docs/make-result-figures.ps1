# Rebuild the small screening figures directly from the exported CSV tables.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$culture = [System.Globalization.CultureInfo]::InvariantCulture
$designs = Import-Csv (Join-Path $root 'phases/phase-5/results/advi/phase5_designs.csv')
$summary = Import-Csv (Join-Path $root 'phases/phase-4/exports/phase4_export_20261225_104731/Phase4_summary.csv')
function number($value) { [double]::Parse($value, $culture) }
function draw($file, $title, $rows) {
    $height = 115 + 45 * $rows.Count
    $svg = [System.Collections.Generic.List[string]]::new()
    $svg.Add("<svg xmlns='http://www.w3.org/2000/svg' width='900' height='$height' viewBox='0 0 900 $height' role='img' aria-label='$title'>")
    $svg.Add("<rect width='900' height='$height' fill='white'/><text x='24' y='29' font-family='sans-serif' font-size='19' font-weight='bold'>$title</text>")
    $svg.Add("<text x='24' y='52' font-family='sans-serif' font-size='12'>Best validation PSNR per seed, mean &#177; sample SD; 5 epochs, 3 seeds</text>")
    $y = 85
    foreach ($row in $rows) {
        $mean = number $row.mean; $sd = number $row.seed_sd
        $end = 235 + 20 * $mean; $left = 235 + 20 * ($mean - $sd); $right = 235 + 20 * ($mean + $sd)
        $width = 20 * $mean; $y2 = $y + 16; $yt = $y + 13; $ym = $y + 8
        $label = [System.Security.SecurityElement]::Escape($row.label)
        $v = $mean.ToString('0.000', $culture); $d = $sd.ToString('0.000', $culture)
        $svg.Add("<text x='24' y='$yt' font-family='sans-serif' font-size='13'>$label</text><rect x='235' y='$y' width='$width' height='16' fill='#26758b'/><line x1='$left' x2='$right' y1='$ym' y2='$ym' stroke='#111' stroke-width='2'/><line x1='$left' x2='$left' y1='$y' y2='$y2' stroke='#111'/><line x1='$right' x2='$right' y1='$y' y2='$y2' stroke='#111'/><text x='755' y='$yt' font-family='sans-serif' font-size='12'>$v &#177; $d</text>")
        $y += 45
    }
    $svg.Add("<text x='235' y='$($height - 12)' font-family='sans-serif' font-size='12'>0 dB</text><text x='725' y='$($height - 12)' font-family='sans-serif' font-size='12'>25 dB</text></svg>")
    [IO.File]::WriteAllLines((Join-Path $root $file), $svg, [Text.UTF8Encoding]::new($false))
}
function selectDesign($ids) {
    foreach ($id in $ids) {
        $d = $designs | Where-Object design -eq $id
        if (@($d).Count -ne 1) { throw "Missing or duplicate design $id" }
        [pscustomobject]@{ label=$id; mean=$d.mean; seed_sd=$d.seed_sd }
    }
}
draw 'phases/phase-3/results/expert-screen.svg' 'Individual bottleneck screening' @(selectDesign @('X_par_F-c02','X_par_W-wll','X_par_S'))
draw 'phases/phase-5/results/router-screen.svg' 'Sequential routing screening' @(selectDesign @('R_seq_region','R_seq_fixed','X_seq_S_W-wll_F-c02','R_seq_image'))
$orderRows = foreach ($group in ($summary | Where-Object Architecture -like 'X_seq_*' | Group-Object Architecture)) {
    $values = @($group.Group | ForEach-Object { number $_.Best_PSNR })
    if ($values.Count -ne 3) { throw "Expected three seeds for $($group.Name)" }
    $mean = ($values | Measure-Object -Average).Average
    $variance = (($values | ForEach-Object { [math]::Pow($_ - $mean, 2) } | Measure-Object -Sum).Sum) / 2
    [pscustomobject]@{ label=$group.Name; mean=$mean.ToString($culture); seed_sd=([math]::Sqrt($variance)).ToString($culture) }
}
draw 'phases/phase-4/results/order-screen.svg' 'Sequential expert order screening' @($orderRows | Sort-Object { number $_.mean } -Descending)
