$ErrorActionPreference = "Stop"
$BranchName = "feat/4layer-mtt-kolesnikova"
$RepoUrl = "https://github.com/christianemaldonadomti/auto-hyperontology.git"

Write-Host "=== Pushing alternate branch $BranchName to $RepoUrl ==="
if (-not (Test-Path ".git")) {
    git init
    git remote add origin $RepoUrl
}
git fetch origin main
git checkout -B $BranchName
git add -A
git commit -m "feat(mtt): implement 4-layer neurosymbolic architecture (Kolesnikova LFs, Sidorov sn-grams, Soft Cosine, CRT) + dual-branch Colab"
git push -u origin $BranchName
Write-Host "Done! Branch $BranchName is now live on GitHub."
