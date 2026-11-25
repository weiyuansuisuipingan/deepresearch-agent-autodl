param([string]$Repository = 'deepresearch-agent-autodl')
$ErrorActionPreference = 'Stop'
# Does not print tokens. Authenticate interactively with gh auth login first.
gh auth status
if ($LASTEXITCODE -ne 0) { throw 'GitHub login is invalid. Run gh auth login --hostname github.com --web.' }
$login = gh api user --jq .login
if ($LASTEXITCODE -ne 0) { throw 'Cannot identify GitHub account.' }
if ($Repository -notmatch '^[A-Za-z0-9_.-]+$') { throw 'Invalid repository name.' }
$remoteName = "$login/$Repository"
$ErrorActionPreference = 'Continue'
$null = gh repo view $remoteName --json name --jq .name 2>$null
$viewExitCode = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($viewExitCode -eq 0) { throw 'Repository already exists. Inspect it manually; this script never overwrites a remote.' }
$description = (Get-Content -Raw -Encoding UTF8 'docs/PROJECT_DESCRIPTION.txt').Trim()
gh repo create $remoteName --public --source . --remote origin --push --description $description
if ($LASTEXITCODE -ne 0) { throw 'Repository creation/push failed; check gh output.' }
gh repo view $remoteName --json url,description,isPrivate
