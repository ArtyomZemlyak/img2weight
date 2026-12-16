# Render an empty numerical worksheet from the original MNIST tensor.
$ErrorActionPreference='Stop'
$root=(New-Item -ItemType Directory -Force "$PSScriptRoot/../../cache/trace9").FullName
$path=Join-Path $PSScriptRoot '../../cache/mnist-test/train-images-idx3-ubyte.gz'
$stream=[IO.File]::OpenRead((Resolve-Path $path))
$zip=[IO.Compression.GzipStream]::new($stream,[IO.Compression.CompressionMode]::Decompress)
# MNIST train index 4, zero-based. The first 16 bytes are the IDX header.
$bytes=[byte[]]::new(16+5*784)
try {$zip.ReadExactly($bytes,0,$bytes.Length)} finally {$zip.Dispose();$stream.Dispose()}
$bmp=[System.Drawing.Bitmap]::new(1344,672)
$g=[System.Drawing.Graphics]::FromImage($bmp)
$g.TextRenderingHint=[System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
function Fill-Block($x,$y,$w,$h,$hex){
  $brush=[System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml('#'+$hex))
  $g.FillRectangle($brush,[int]$x,[int]$y,[int]$w,[int]$h)
  $brush.Dispose()
}
function Draw-Label($msg,$x,$y,$sz,$hex='192B42'){
  $font=[System.Drawing.Font]::new('Arial',$sz,[System.Drawing.FontStyle]::Bold,[System.Drawing.GraphicsUnit]::Pixel)
  $brush=[System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml('#'+$hex))
  $g.DrawString($msg,$font,$brush,[single]$x,[single]$y)
  $brush.Dispose()
  $font.Dispose()
}
function Draw-Digit($x,$y,$s){
  for($j=0;$j -lt 28;$j++){for($i=0;$i -lt 28;$i++){
    $gray=([int]$bytes[16+4*784+28*$j+$i]).ToString('X2')
    Fill-Block ($x+$i*$s) ($y+$j*$s) $s $s ($gray*3)
  }}
}
Fill-Block 0 0 1344 672 'F1F4F8'
Fill-Block 0 0 672 672 '142233'
Draw-Digit 10 10 2
for($i=0;$i -lt 4;$i++){
  $x=76+148*$i
  Draw-Label ('CHANNEL  '+($i+1)) ($x+18) 30 16 'FFFFFF'
  Draw-Label (@('MASK','FILTER','ReLU','OUTPUT')[$i]) 6 ($x+48) 14 'FFFFFF'
  Draw-Label (@('28 x 28','3 x 3','28 x 28','7 x 7')[$i]) 8 ($x+69) 13 '6EE7CE'
  for($j=0;$j -lt 4;$j++){
    $y=76+148*$j
    Fill-Block $x $y 140 140 '000000'
    $n=@(1,3,1,7)[$j]
    for($l=1;$l -lt $n;$l++){
      $pos=[int](140*$l/$n)
      Fill-Block ($x+$pos) $y 1 140 '3C485C'
      Fill-Block $x ($y+$pos) 140 1 '3C485C'
    }
  }
}
Draw-Digit 690 16 5
Draw-Label 'MNIST    /    9' 847 18 24
Draw-Label 'INPUT    28 x 28' 848 54 15 '446282'
Draw-Label 'RED   +1' 848 86 15 'B82239'
Draw-Label 'BLUE  -1' 848 108 15 '2357C9'
Draw-Label 'BLACK   0' 848 130 15
Draw-Label 'TEST PATCHES' 1060 17 16
for($p=0;$p -lt 2;$p++){
  $x=1088+140*$p
  Draw-Label (@('A','B')[$p]) ($x-25) 83 16
  for($j=0;$j -lt 3;$j++){for($i=0;$i -lt 3;$i++){
    $val=[int]($(if($p){$j -lt 2}else{$i -lt 2}))
    Fill-Block ($x+32*$i) (50+32*$j) 31 31 'D7E3ED'
    Draw-Label "$val" ($x+10+32*$i) (55+32*$j) 18
  }}
}
for($i=0;$i -lt 4;$i++){
  $y=172+100*$i
  Fill-Block 688 $y 640 94 'FFFFFF'
  Fill-Block 688 $y 4 94 '087664'
  Draw-Label ('K'+($i+1)) 700 ($y+8) 16 '087664'
}
Fill-Block 688 572 640 86 'FFFFFF'
Draw-Label 'RESULT' 700 580 14 '087664'
$bmp.Save("$root/rebuilt.png",[System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose()
$bmp.Dispose()
