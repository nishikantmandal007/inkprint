#!/usr/bin/env bash
# Inkprint installer.
#   curl -fsSL https://raw.githubusercontent.com/nishikantmandal007/inkprint/main/install.sh | bash
# or, from a clone:  ./install.sh
# Options (env vars): INKPRINT_DIR=~/Inkprint   INKPRINT_SKIP_MODELS=1 (don't pre-download models)
set -euo pipefail

REPO="https://github.com/nishikantmandal007/inkprint.git"
say() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }

# 1. Get the code: use this folder if we are inside a clone, otherwise clone/update ~/Inkprint.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/app.py" ] && [ -d "$SCRIPT_DIR/textforensics" ]; then
  DIR="$SCRIPT_DIR"
else
  DIR="${INKPRINT_DIR:-$HOME/Inkprint}"
  command -v git >/dev/null || { echo "git is required (macOS: xcode-select --install)"; exit 1; }
  if [ -d "$DIR/.git" ]; then say "Updating $DIR"; git -C "$DIR" pull --ff-only
  else say "Downloading Inkprint to $DIR"; git clone --depth 1 "$REPO" "$DIR"; fi
fi
cd "$DIR"

# 2. uv (fast Python package manager) — install it if missing.
if ! command -v uv >/dev/null; then
  say "Installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 3. Python environment and dependencies.
say "Creating Python environment"
uv venv --python 3.12 --allow-existing .venv >/dev/null
uv pip install --python .venv -q -r requirements.txt

# 4. Pre-download the two reference models (~2 GB, once) so the first launch is fast.
if [ -z "${INKPRINT_SKIP_MODELS:-}" ]; then
  say "Downloading models (~2 GB, first time only)"
  .venv/bin/python -c "from textforensics.analysis import load_causal, pick_device as d
for m in ('Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-0.5B-Instruct'): load_causal(m, d())" 2>/dev/null
fi

# 5. macOS: build ~/Applications/Inkprint.app (opens in its own window, stops when closed).
if [ "$(uname)" = "Darwin" ]; then
  APP="$HOME/Applications/Inkprint.app"
  say "Building $APP"
  rm -rf "$APP"
  mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
  cp assets/Inkprint.icns "$APP/Contents/Resources/Inkprint.icns"
  cat > "$APP/Contents/MacOS/launch" <<EOF
#!/bin/sh
exec "$DIR/.venv/bin/python" "$DIR/desktop.py"
EOF
  chmod +x "$APP/Contents/MacOS/launch"
  cat > "$APP/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Inkprint</string>
  <key>CFBundleDisplayName</key><string>Inkprint</string>
  <key>CFBundleIdentifier</key><string>io.github.inkprint</string>
  <key>CFBundleExecutable</key><string>launch</string>
  <key>CFBundleIconFile</key><string>Inkprint</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
EOF
  touch "$APP"
  say "Done. Open Inkprint from Launchpad, Spotlight or ~/Applications."
else
  say "Done. Start it with:  cd \"$DIR\" && .venv/bin/python desktop.py   (or: .venv/bin/streamlit run app.py)"
fi
