param(
    [string]$CaptureFile = ""
)

$deck = Join-Path (Split-Path $PSScriptRoot -Parent) "pc-bridge\persona_deck.py"
if ($CaptureFile) {
    python $deck $CaptureFile
} else {
    python $deck
}
