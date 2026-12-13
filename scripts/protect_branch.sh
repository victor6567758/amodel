#!/usr/bin/env bash
# Usage: scripts/protect_branch.sh OWNER/REPO [auto|human] [branch]
#   auto  : merge is allowed once CI and the AI reviewer's status are green (AUTO_MERGE=true)
#   human : additionally requires one human approval (AUTO_MERGE=false)
# Needs the GitHub CLI (`gh`) logged in as a repo admin.
set -euo pipefail
REPO="${1:?OWNER/REPO}"; MODE="${2:-auto}"; BRANCH="${3:-master}"

case "$MODE" in
  auto|human) ;;
  *) echo "unknown mode '$MODE': use auto or human" >&2; exit 2 ;;
esac
if [ "$MODE" = "human" ]; then
  REVIEWS='{"required_approving_review_count": 1}'
else
  REVIEWS='null'
fi

gh api -X PUT "repos/$REPO/branches/$BRANCH/protection" --input - <<JSON
{
  "required_status_checks": {
    "strict": false,
    "contexts": ["lint", "security", "tests", "ac-coverage", "ai-review/approved"]
  },
  "enforce_admins": true,
  "required_pull_request_reviews": $REVIEWS,
  "restrictions": null
}
JSON
echo "Protected $BRANCH on $REPO in '$MODE' mode."
