#!/usr/bin/env bash
# Opens or updates the `ci-nightly` tracking issue after a nightly run that did
# not succeed. Reads from the environment: GH_TOKEN, GH_REPO, RUN_URL,
# BACKEND_RESULT, KERAS_RESULT, KERASHUB_RESULT, KERAS_SHA, KERASHUB_SHA,
# KERAS_FAILED and KERASHUB_FAILED.
set -euo pipefail

commit_url() {
  if [ -n "$2" ]; then
    echo "https://github.com/keras-team/$1/commit/$2"
  else
    echo "unknown"
  fi
}

failed_tests=$(
  if [ -n "${KERAS_FAILED:-}" ]; then printf '%s\n' "$KERAS_FAILED"; fi
  if [ -n "${KERASHUB_FAILED:-}" ]; then printf '%s\n' "$KERASHUB_FAILED"; fi
)
jobs="backend tests ${BACKEND_RESULT:-unknown}, Keras tests ${KERAS_RESULT:-unknown}, KerasHub tests ${KERASHUB_RESULT:-unknown}"
{
  echo "Run: $RUN_URL"
  echo "Ref: ${GITHUB_REF_NAME:-unknown}"
  echo "Jobs: $jobs"
  echo "Keras commit: $(commit_url keras "${KERAS_SHA:-}")"
  echo "KerasHub commit: $(commit_url keras-hub "${KERASHUB_SHA:-}")"
  echo
  if [ -n "$failed_tests" ]; then
    echo "Failing tests:"
    echo '```'
    echo "$failed_tests"
    echo '```'
  else
    echo "No test summary: the run failed before the tests ran, failed in the backend tests, or timed out. See the run log."
  fi
} > details.md

gh label create ci-nightly --color B60205 \
  --description "Nightly CI against Keras and KerasHub master is failing" --force
issue=$(gh issue list --label ci-nightly --state open \
  --author "app/github-actions" --json number --jq '.[0].number // empty')
if [ -n "$issue" ]; then
  last=$(gh issue view "$issue" --json body,comments --jq \
    '[.body] + [.comments[] | select(.author.login == "github-actions") | .body] | last')
  previous=$(printf '%s\n' "$last" | sed -n '/^```$/,/^```$/p' | sed '1d;$d')
  previous_jobs=$(printf '%s\n' "$last" | sed -n 's/^Jobs: //p' | tail -n 1)
  # The job results are compared too: they are the only signal when there is
  # no test list (backend tests, install failure, timeout), and they show a
  # second job starting to fail behind an unchanged list.
  if [ "$previous" = "$failed_tests" ] && [ "$previous_jobs" = "$jobs" ]; then
    echo "Same failure as the last report, not commenting."
    exit 0
  fi
  { echo "The nightly run did not pass again."; echo; cat details.md; } > comment.md
  gh issue comment "$issue" --body-file comment.md
else
  {
    echo "The nightly run against Keras and KerasHub master did not pass."
    echo
    cat details.md
    echo
    echo "This issue closes itself when the nightly passes again."
  } > issue.md
  gh issue create --label ci-nightly \
    --title "Nightly CI against Keras and KerasHub master is failing" \
    --body-file issue.md
fi
