function Resolve-LauncherJava {
    param([string]$RequestedPath)

    if ($RequestedPath) {
        if (-not (Test-Path -LiteralPath $RequestedPath -PathType Leaf)) {
            throw "Missing Java launcher at $RequestedPath."
        }
        return (Resolve-Path -LiteralPath $RequestedPath).Path
    }

    if ($env:JAVA_HOME) {
        $javaHomeExecutable = Join-Path $env:JAVA_HOME 'bin\java.exe'
        if (Test-Path -LiteralPath $javaHomeExecutable -PathType Leaf) {
            return $javaHomeExecutable
        }
    }

    $command = Get-Command java -CommandType Application -ErrorAction Stop | Select-Object -First 1
    return $command.Source
}

function Repair-MissingWorld {
    # Minecraft 1.8.9 rewrites level.dat through level.dat_new and level.dat_old. While
    # any of the three survives, the mod validates them and restores level.dat from the
    # newest complete copy. A save with none of them would load as generated terrain,
    # so it is moved aside for inspection and replaced with a fresh void world.
    # Returns the directory the damaged save was moved to, or $null.
    param(
        [Parameter(Mandatory = $true)][string]$InstanceDirectory,
        [Parameter(Mandatory = $true)][string]$World,
        [string]$Python
    )

    $worldDirectory = Join-Path (Join-Path $InstanceDirectory 'saves') $World
    foreach ($levelFile in @('level.dat', 'level.dat_new', 'level.dat_old')) {
        if (Test-Path -LiteralPath (Join-Path $worldDirectory $levelFile) -PathType Leaf) {
            return $null
        }
    }

    if (-not $Python) {
        $command = Get-Command python -CommandType Application -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if (-not $command) {
            throw ("World '$World' in $InstanceDirectory has no level.dat, level.dat_new or " +
                "level.dat_old, and Python is not on PATH to regenerate it with " +
                "template\create_void_world.py.")
        }
        $Python = $command.Source
    }

    $brokenDirectory = $null
    if (Test-Path -LiteralPath $worldDirectory) {
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
        $brokenDirectory = Join-Path $InstanceDirectory "$World-broken-$stamp"
        # Fails while another client still holds files in the save open, as it should.
        Move-Item -LiteralPath $worldDirectory -Destination $brokenDirectory -ErrorAction Stop
        Write-Warning "World '$World' had no level.dat; moved it to $brokenDirectory."
    }
    & $Python (Join-Path $PSScriptRoot 'template\create_void_world.py') $worldDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "Could not regenerate the void world '$World' (Python exited with $LASTEXITCODE)."
    }
    Write-Warning "Generated a fresh void world at $worldDirectory."
    return $brokenDirectory
}

function Get-JarSha256 {
    param([Parameter(Mandatory = $true)][string]$Path)

    $resolvedPath = (Resolve-Path -LiteralPath $Path).Path
    $algorithm = [System.Security.Cryptography.SHA256]::Create()
    try {
        $stream = [System.IO.File]::OpenRead($resolvedPath)
        try {
            return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-', '')
        }
        finally {
            $stream.Dispose()
        }
    }
    finally {
        $algorithm.Dispose()
    }
}
