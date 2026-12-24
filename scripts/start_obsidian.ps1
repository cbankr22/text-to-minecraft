# Start the local CraftGVT Obsidian 1.0 GPU server for `/ttmc obsidian <prompt>` in Minecraft.
Set-Location (Split-Path -Parent $PSScriptRoot)
& .\.venv_teacher\Scripts\python.exe scripts\obsidian_server.py @args
