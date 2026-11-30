#!/usr/bin/env bash
# End-to-end check in one command: core (trained on the bundled sample) → guard → scenarios over HTTP
# through the guard API (bank and operator keys) and the core API.
# Details in e2e/README.md. Exit code ≠ 0 on any FAIL.
set -u
set -m  # each background service gets its own process group: uv is stopped together with uvicorn

E2E_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$E2E_DIR/.." && pwd)"
LOGS="$E2E_DIR/.logs"
FIXTURE_DIR="$ROOT/tests/fixtures/upload"
READY_TIMEOUT_S="${E2E_READY_TIMEOUT_S:-180}"

mkdir -p "$LOGS"
: >"$LOGS/core.log"; : >"$LOGS/guard.log"; : >"$LOGS/bootstrap.log"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/ti-e2e.XXXXXX")"
STEPS="$TMP/steps.jsonl"
RESULTS="$TMP/results.json"
: >"$STEPS"
PGIDS=""

cleanup() {
  local code=$?
  trap - EXIT INT TERM
  for g in $PGIDS; do kill -TERM -- "-$g" 2>/dev/null; done
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    alive=""
    for g in $PGIDS; do kill -0 -- "-$g" 2>/dev/null && alive=1; done
    [ -z "$alive" ] && break
    sleep 0.5
  done
  for g in $PGIDS; do kill -KILL -- "-$g" 2>/dev/null; done
  rm -rf "$TMP"
  exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# --- helpers -----------------------------------------------------------------

step() {  # step <name> <PASS|FAIL> <what was received>
  python3 - "$STEPS" "$1" "$2" "$3" <<'PY'
import json, sys
path, name, status, detail = sys.argv[1:5]
with open(path, "a", encoding="utf-8") as f:
    f.write(json.dumps({"scenario": name, "status": status, "detail": detail}, ensure_ascii=False) + "\n")
PY
  echo "[$2] $1: $3" >&2
}

free_port() {
  python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'
}

gen_key() {
  python3 -c 'import secrets; print(secrets.token_urlsafe(24))'
}

wait_http() {  # wait_http <url> <pgid> → 0 once url answers 200; prints the final code
  local url=$1 pgid=$2 deadline=$(( $(date +%s) + READY_TIMEOUT_S )) code
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if ! kill -0 -- "-$pgid" 2>/dev/null; then echo "process exited"; return 1; fi
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "$url" || true)
    [ "$code" = "200" ] && { echo 200; return 0; }
    sleep 1
  done
  echo "no 200 within ${READY_TIMEOUT_S} s (last code ${code:-—})"
  return 1
}

print_table() {
  python3 - "$STEPS" "$RESULTS" <<'PY'
import json, os, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
if os.path.exists(sys.argv[2]):
    rows += json.load(open(sys.argv[2], encoding="utf-8"))
w = max([len(r["scenario"]) for r in rows] + [8])
print()
print(f"{'scenario'.ljust(w)} | result | details")
print(f"{'-' * w}-+--------+-{'-' * 60}")
for r in rows:
    print(f"{r['scenario'].ljust(w)} | {r['status'].ljust(6)} | {r['detail']}")
fails = sum(r["status"] != "PASS" for r in rows)
print(f"\ntotal {len(rows)}, FAIL {fails}; logs: e2e/.logs/")
PY
}

abort() {  # stop during setup: nothing else was started
  step "scenarios" "FAIL" "not run: $1"
  print_table
  exit 1
}

tail_log() { echo "--- tail of $1 ---" >&2; tail -n 30 "$1" >&2; }

# --- keys and environment (generated locally, never leave the machine) -------

READ_KEY=$(gen_key); DATA_KEY=$(gen_key); ADMIN_KEY=$(gen_key)
BANK_KEY=$(gen_key); OPERATOR_KEY=$(gen_key)
CORE_PORT=$(free_port); GUARD_PORT=$(free_port)
CORE_URL="http://127.0.0.1:$CORE_PORT"
GUARD_URL="http://127.0.0.1:$GUARD_PORT"

# Do not inherit the caller's environment: file storage, no external history source.
unset TI_DATABASE_URL TI_ALLOW_NO_AUTH TI_ALLOW_EMPTY_IBAN_KEY GUARD_ALLOW_NO_AUTH PORT GUARD_CORE_TIMEOUT_S \
  TI_BANK_URL TI_BANK_KEY

export TI_DATA_DIR="$TMP/core-data"
export TI_IBAN_HASH_KEY="ti-fixture-iban-key"   # the key the sample data was hashed with
mkdir -p "$TI_DATA_DIR"

# --- 1. core: the sample into both stores (training and customer history) ------
# On a sample of a few dozen rows some control cases fail: --force approves the release
# despite them (this is recorded in the registry).

echo "core: bootstrapping the sample into $TI_DATA_DIR (log e2e/.logs/bootstrap.log)" >&2
if (cd "$ROOT" && uv run ti bootstrap "$FIXTURE_DIR" --force) >"$LOGS/bootstrap.log" 2>&1; then
  step "core: bootstrap --force" PASS "commit TRAINING + SERVING → train → approve(force) → promote"
else
  rc=$?
  step "core: bootstrap --force" FAIL "exit code $rc, see e2e/.logs/bootstrap.log"
  tail_log "$LOGS/bootstrap.log"; abort "bootstrap failed"
fi

(cd "$ROOT" && TI_READ_KEY="$READ_KEY" TI_DATA_KEY="$DATA_KEY" TI_ADMIN_KEY="$ADMIN_KEY" \
  exec uv run ti serve --host 127.0.0.1 --port "$CORE_PORT") </dev/null >"$LOGS/core.log" 2>&1 &
CORE_PGID=$!; PGIDS="$PGIDS $CORE_PGID"

if res=$(wait_http "$CORE_URL/readyz" "$CORE_PGID"); then
  step "core: ready" PASS "/readyz 200 on :$CORE_PORT"
else
  step "core: ready" FAIL "$res"; tail_log "$LOGS/core.log"; abort "core did not start"
fi

mode_out=$(curl -s -w '\n%{http_code}' --max-time 30 -X PUT "$CORE_URL/v1/settings/mode" \
  -H "X-API-Key: $ADMIN_KEY" -H "X-Actor: e2e" -H "Content-Type: application/json" \
  -d '{"mode": "LIVE", "reason": "e2e"}')
mode_code=$(printf '%s' "$mode_out" | tail -n 1)
mode_now=$(curl -s --max-time 10 "$CORE_URL/v1/settings/mode" -H "X-API-Key: $READ_KEY" \
  | python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("mode"))
except Exception: print("?")')
if [ "$mode_code" = "200" ] && [ "$mode_now" = "LIVE" ]; then
  step "core: LIVE mode" PASS "PUT /v1/settings/mode → 200, GET → LIVE"
else
  step "core: LIVE mode" FAIL "PUT → $mode_code ($(printf '%s' "$mode_out" | head -n 1 | cut -c1-200)), GET → $mode_now"
  abort "core did not switch to LIVE"
fi

# --- 2. guard ------------------------------------------------------------------
# Default timeout (not overridden): guard waits for the core GUARD_CORE_TIMEOUT_S = 5 s.

(cd "$ROOT/guard" && GUARD_DATA_DIR="$TMP/guard-data" GUARD_CORE_URL="$CORE_URL" GUARD_CORE_KEY="$DATA_KEY" \
  GUARD_FAIL_MODE=open GUARD_BANK_KEY="$BANK_KEY" GUARD_OPERATOR_KEY="$OPERATOR_KEY" \
  exec uv run guard serve --host 127.0.0.1 --port "$GUARD_PORT") </dev/null >"$LOGS/guard.log" 2>&1 &
GUARD_PGID=$!; PGIDS="$PGIDS $GUARD_PGID"
if res=$(wait_http "$GUARD_URL/healthz" "$GUARD_PGID"); then
  step "guard: ready" PASS "/healthz 200 on :$GUARD_PORT, core $CORE_URL"
else
  step "guard: ready" FAIL "$res"; tail_log "$LOGS/guard.log"; abort "guard did not start"
fi

# --- 3. scenarios --------------------------------------------------------------

E2E_CORE_URL="$CORE_URL" E2E_GUARD_URL="$GUARD_URL" \
E2E_READ_KEY="$READ_KEY" E2E_DATA_KEY="$DATA_KEY" E2E_ADMIN_KEY="$ADMIN_KEY" \
E2E_BANK_KEY="$BANK_KEY" E2E_OPERATOR_KEY="$OPERATOR_KEY" \
E2E_CORE_PGID="$CORE_PGID" E2E_FIXTURE="$FIXTURE_DIR/control_cases.json" E2E_RESULTS="$RESULTS" \
  python3 -I "$E2E_DIR/scenarios.py"
scen_rc=$?
[ -f "$RESULTS" ] || step "scenarios" FAIL "scenarios.py exited with code $scen_rc and no results"

# --- 4. summary ----------------------------------------------------------------

print_table
python3 - "$STEPS" "$RESULTS" <<'PY'
import json, os, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
if os.path.exists(sys.argv[2]):
    rows += json.load(open(sys.argv[2], encoding="utf-8"))
sys.exit(1 if not rows or any(r["status"] != "PASS" for r in rows) else 0)
PY
exit $?
