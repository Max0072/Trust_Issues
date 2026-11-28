#!/usr/bin/env bash
# Сквозная проверка Trust Issues одной командой: demo-bank (база банка) → ядро (обучение из образца, история клиентов
# забирается из базы банка при старте) → guard → сценарии через HTTP.
# Подробности — e2e/README.md. Код выхода ≠ 0 при любом FAIL.
set -u
set -m  # каждый фоновый сервис — своя группа процессов: гасим uv вместе с uvicorn

E2E_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$E2E_DIR/.." && pwd)"
LOGS="$E2E_DIR/.logs"
FIXTURE_DIR="$ROOT/tests/fixtures/upload"
READY_TIMEOUT_S="${E2E_READY_TIMEOUT_S:-180}"

mkdir -p "$LOGS"
: >"$LOGS/core.log"; : >"$LOGS/guard.log"; : >"$LOGS/demo-bank.log"; : >"$LOGS/bootstrap.log"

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

# --- вспомогательное ---------------------------------------------------------

step() {  # step <имя> <PASS|FAIL> <что получено>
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

wait_http() {  # wait_http <url> <pgid> → 0, когда url отвечает 200; печатает итоговый код
  local url=$1 pgid=$2 deadline=$(( $(date +%s) + READY_TIMEOUT_S )) code
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if ! kill -0 -- "-$pgid" 2>/dev/null; then echo "процесс завершился"; return 1; fi
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "$url" || true)
    [ "$code" = "200" ] && { echo 200; return 0; }
    sleep 1
  done
  echo "нет 200 за ${READY_TIMEOUT_S} с (последний код ${code:-—})"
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
print(f"{'сценарий'.ljust(w)} | итог | что получено")
print(f"{'-' * w}-+------+-{'-' * 60}")
for r in rows:
    print(f"{r['scenario'].ljust(w)} | {r['status'].ljust(4)} | {r['detail']}")
fails = sum(r["status"] != "PASS" for r in rows)
print(f"\nвсего {len(rows)}, FAIL {fails}; логи: e2e/.logs/")
PY
}

abort() {  # остановка на подготовке: остальное не запускалось
  step "сценарии" "FAIL" "не запускались: $1"
  print_table
  exit 1
}

tail_log() { echo "--- хвост $1 ---" >&2; tail -n 30 "$1" >&2; }

# --- ключи и окружение (сгенерированы на месте, наружу не уходят) ------------

READ_KEY=$(gen_key); DATA_KEY=$(gen_key); ADMIN_KEY=$(gen_key)
BANK_KEY=$(gen_key); OPERATOR_KEY=$(gen_key); EXPORT_KEY=$(gen_key)
CORE_PORT=$(free_port); GUARD_PORT=$(free_port); DEMO_PORT=$(free_port)
CORE_URL="http://127.0.0.1:$CORE_PORT"
GUARD_URL="http://127.0.0.1:$GUARD_PORT"
DEMO_URL="http://127.0.0.1:$DEMO_PORT"

# Не тянуть чужое окружение: файловые хранилища, без песочницы BoC, без fake-guard.
unset TI_DATABASE_URL TI_ALLOW_NO_AUTH TI_ALLOW_EMPTY_IBAN_KEY GUARD_ALLOW_NO_AUTH DEMO_FAKE DEMO_FAKE_MODE \
  BOC_CLIENT_ID BOC_CLIENT_SECRET BOC_SUBSCRIPTION_ID BOC_DEBTOR_ACCOUNT_ID BOC_REDIRECT_URI \
  BOC_BASE_URL BOC_TIMEOUT_S BOC_CREDITOR_BANK_ID PORT GUARD_CORE_TIMEOUT_S DEMO_GUARD_TIMEOUT_S \
  TI_BANK_URL TI_BANK_KEY DEMO_BANK_DATA DEMO_EXPORT_KEY

export TI_DATA_DIR="$TMP/core-data"
export TI_IBAN_HASH_KEY="ti-fixture-iban-key"   # ключ, которым захешированы данные образца
mkdir -p "$TI_DATA_DIR"

# --- 1. demo-bank: база банка (каталог образца), выгрузка для ядра ----------------
# Поднимается первым: ядро при старте само забирает у него историю клиентов. guard ещё нет — demo-bank к нему
# ходит только по запросам экранов, готовность — /demo/config.

(cd "$ROOT/apps/demo-bank" && DEMO_GUARD_URL="$GUARD_URL" DEMO_GUARD_BANK_KEY="$BANK_KEY" \
  DEMO_GUARD_OPERATOR_KEY="$OPERATOR_KEY" DEMO_OPERATOR_NAME="e2e.operator" \
  DEMO_BANK_DATA="$FIXTURE_DIR" DEMO_EXPORT_KEY="$EXPORT_KEY" \
  PORT="$DEMO_PORT" exec uv run demo-bank) </dev/null >"$LOGS/demo-bank.log" 2>&1 &
DEMO_PGID=$!; PGIDS="$PGIDS $DEMO_PGID"
if res=$(wait_http "$DEMO_URL/demo/config" "$DEMO_PGID"); then
  sandbox=$(curl -s --max-time 5 "$DEMO_URL/demo/config" | python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("bank_sandbox"))
except Exception: print("?")')
  if [ "$sandbox" = "False" ]; then
    step "demo-bank: готов" PASS "/demo/config 200 на :$DEMO_PORT, база банка $FIXTURE_DIR, BoC не настроен (исполнение имитируется)"
  else
    step "demo-bank: готов" FAIL "bank_sandbox=$sandbox: ожидалась имитация исполнения"; abort "demo-bank не в режиме имитации"
  fi
else
  step "demo-bank: готов" FAIL "$res"; tail_log "$LOGS/demo-bank.log"; abort "demo-bank не поднялся"
fi

# --- 2. ядро: обучение на образце, история клиентов — из базы банка ----------------

echo "ядро: bootstrap образца в $TI_DATA_DIR только в контур обучения (лог e2e/.logs/bootstrap.log)" >&2
if (cd "$ROOT" && uv run ti bootstrap "$FIXTURE_DIR" --force --no-serving) >"$LOGS/bootstrap.log" 2>&1; then
  step "ядро: bootstrap --force --no-serving" PASS "commit TRAINING → train → approve(force) → promote; история клиентов пуста"
else
  rc=$?
  step "ядро: bootstrap --force --no-serving" FAIL "код $rc, см. e2e/.logs/bootstrap.log"
  tail_log "$LOGS/bootstrap.log"; abort "bootstrap не прошёл"
fi

(cd "$ROOT" && TI_READ_KEY="$READ_KEY" TI_DATA_KEY="$DATA_KEY" TI_ADMIN_KEY="$ADMIN_KEY" \
  TI_BANK_URL="$DEMO_URL" TI_BANK_KEY="$EXPORT_KEY" \
  exec uv run ti serve --host 127.0.0.1 --port "$CORE_PORT") </dev/null >"$LOGS/core.log" 2>&1 &
CORE_PGID=$!; PGIDS="$PGIDS $CORE_PGID"

# Готовность: /readyz (503, пока идёт инициализация истории клиентов из базы банка); пока маршрута нет (404) —
# /healthz с "mode": "full".
ready=""
deadline=$(( $(date +%s) + READY_TIMEOUT_S ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  kill -0 -- "-$CORE_PGID" 2>/dev/null || break
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "$CORE_URL/readyz" || true)
  if [ "$code" = "200" ]; then ready="/readyz 200"; break; fi
  if [ "$code" = "404" ] && curl -s --max-time 3 "$CORE_URL/healthz" | grep -q '"mode": *"full"'; then
    ready="/readyz нет (404), /healthz mode=full"; break
  fi
  sleep 1
done
if [ -n "$ready" ]; then
  step "ядро: готово" PASS "$ready на :$CORE_PORT"
else
  step "ядро: готово" FAIL "нет /readyz 200 за ${READY_TIMEOUT_S} с (последний код ${code:-—})"
  tail_log "$LOGS/core.log"; abort "ядро не поднялось"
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
  step "ядро: режим LIVE" PASS "PUT /v1/settings/mode → 200, GET → LIVE"
else
  step "ядро: режим LIVE" FAIL "PUT → $mode_code ($(printf '%s' "$mode_out" | head -n 1 | cut -c1-200)), GET → $mode_now"
  abort "ядро не перешло в LIVE"
fi

# --- 3. guard ------------------------------------------------------------------
# Таймауты по умолчанию (не переопределяются): guard ждёт ядро GUARD_CORE_TIMEOUT_S = 5 с,
# demo-bank ждёт guard DEMO_GUARD_TIMEOUT_S = 10 с — так их проверяет и e2e.

(cd "$ROOT/guard" && GUARD_DATA_DIR="$TMP/guard-data" GUARD_CORE_URL="$CORE_URL" GUARD_CORE_KEY="$DATA_KEY" \
  GUARD_FAIL_MODE=open GUARD_BANK_KEY="$BANK_KEY" GUARD_OPERATOR_KEY="$OPERATOR_KEY" \
  exec uv run guard serve --host 127.0.0.1 --port "$GUARD_PORT") </dev/null >"$LOGS/guard.log" 2>&1 &
GUARD_PGID=$!; PGIDS="$PGIDS $GUARD_PGID"
if res=$(wait_http "$GUARD_URL/healthz" "$GUARD_PGID"); then
  step "guard: готов" PASS "/healthz 200 на :$GUARD_PORT, ядро $CORE_URL"
else
  step "guard: готов" FAIL "$res"; tail_log "$LOGS/guard.log"; abort "guard не поднялся"
fi

# --- 4. сценарии ---------------------------------------------------------------

E2E_CORE_URL="$CORE_URL" E2E_GUARD_URL="$GUARD_URL" E2E_DEMO_URL="$DEMO_URL" \
E2E_READ_KEY="$READ_KEY" E2E_DATA_KEY="$DATA_KEY" E2E_ADMIN_KEY="$ADMIN_KEY" \
E2E_CORE_PGID="$CORE_PGID" E2E_FIXTURE="$FIXTURE_DIR/control_cases.json" E2E_RESULTS="$RESULTS" \
  python3 -I "$E2E_DIR/scenarios.py"
scen_rc=$?
[ -f "$RESULTS" ] || step "сценарии" FAIL "scenarios.py завершился с кодом $scen_rc без результатов"

# --- 5. итог -------------------------------------------------------------------

print_table
python3 - "$STEPS" "$RESULTS" <<'PY'
import json, os, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
if os.path.exists(sys.argv[2]):
    rows += json.load(open(sys.argv[2], encoding="utf-8"))
sys.exit(1 if not rows or any(r["status"] != "PASS" for r in rows) else 0)
PY
exit $?
