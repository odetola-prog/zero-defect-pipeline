#!/usr/bin/env bash
# Install a local Git pre-commit hook that automatically refreshes COMMAND_GUIDE.md
# and COMMAND_REGISTRY.json before every commit so your local pushes stay in sync.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOOK_PATH="${REPO_ROOT}/.git/hooks/pre-commit"

cat > "${HOOK_PATH}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(git rev-parse --show-toplevel)"
if [ -f "${REPO_ROOT}/scripts/generate_command_guide.py" ]; then
  python3 "${REPO_ROOT}/scripts/generate_command_guide.py" >/dev/null
  git add "${REPO_ROOT}/COMMAND_GUIDE.md" "${REPO_ROOT}/COMMAND_REGISTRY.json"
fi
EOF

chmod +x "${HOOK_PATH}"
echo "Installed pre-commit hook at ${HOOK_PATH}"
echo "COMMAND_GUIDE.md and COMMAND_REGISTRY.json will now auto-update on every local commit."
