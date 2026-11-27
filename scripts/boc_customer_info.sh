#!/usr/bin/env bash
# Запрос данных клиента из песочницы BoC: GET /v1/customer-information/{userId}.
#
# Запуск из корня репозитория:
#   scripts/boc_customer_info.sh                 # userId = 999999
#   scripts/boc_customer_info.sh CLW123          # свой userId
#   scripts/boc_customer_info.sh CLW123 -v       # плюс заголовки запроса (ключи скрыты)
#
# Нужны в .env: BOC_CLIENT_ID, BOC_CLIENT_SECRET.
# Необязательно: BOC_BASE_URL, BOC_SUBSCRIPTION_ID (активная подписка с блоком customerInformation).
# Каждый запуск тратит 2 запроса из лимита приложения (1000).
set -euo pipefail

cd "$(dirname "$0")/.."
[ -f .env ] || { echo "Нет .env в корне репозитория" >&2; exit 1; }
set -a; . ./.env; set +a

: "${BOC_CLIENT_ID:?нет BOC_CLIENT_ID в .env}"
: "${BOC_CLIENT_SECRET:?нет BOC_CLIENT_SECRET в .env}"
B="${BOC_BASE_URL:-https://sandbox-apis.bankofcyprus.com/df-boc-org-sb/sb/psd2}"
SUB="${BOC_SUBSCRIPTION_ID:-Subid000001-1795803654232}"
USER_ID="${1:-999999}"
VERBOSE="${2:-}"

mask() { sed -E "s/${BOC_CLIENT_ID}/<client_id>/g; s/${BOC_CLIENT_SECRET}/<client_secret>/g; s/(Bearer )[A-Za-z0-9._-]+/\1<token>/g"; }

# 1. Токен приложения
TOKEN_JSON=$(curl -sS -m 30 -X POST "$B/oauth2/token" \
  --data-urlencode grant_type=client_credentials \
  --data-urlencode "client_id=$BOC_CLIENT_ID" \
  --data-urlencode "client_secret=$BOC_CLIENT_SECRET" \
  --data-urlencode scope=TPPOAuth2Security)
TOKEN=$(printf '%s' "$TOKEN_JSON" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("access_token",""))' 2>/dev/null || true)
if [ -z "$TOKEN" ]; then
  echo "Не удалось получить токен:" >&2
  printf '%s\n' "$TOKEN_JSON" | mask >&2
  exit 1
fi

# 2. Данные клиента
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
curl -sS -m 30 -D "$TMP/headers" -o "$TMP/body" ${VERBOSE:+-v} \
  "$B/v1/customer-information/$USER_ID?client_id=$BOC_CLIENT_ID&client_secret=$BOC_CLIENT_SECRET" \
  -H "Authorization: Bearer $TOKEN" \
  -H "client_id: $BOC_CLIENT_ID" \
  -H "tppId: singpaymentdata" \
  -H "subscriptionId: $SUB" \
  -H "journeyId: $(uuidgen 2>/dev/null || python3 -c 'import uuid;print(uuid.uuid4())')" \
  -H "timeStamp: $(date +%s)" \
  -H "originUserId: trustissues" \
  -H "x-fapifinancial-id: BCYPCY2N" \
  -H "x-fapicustomer-ipaddress: 10.0.0.1" \
  -H "Accept: application/json" 2> "$TMP/verbose" || true

if [ -n "$VERBOSE" ]; then
  echo "--- запрос"
  grep -E '^> ' "$TMP/verbose" | mask
fi

echo "--- ответ"
echo "userId:       $USER_ID"
echo "subscription: $SUB"
head -1 "$TMP/headers" | tr -d '\r'
grep -iE '^(X-Backside-Transport|X-RateLimit-Remaining):' "$TMP/headers" | tr -d '\r' || true
echo
if [ -s "$TMP/body" ]; then
  python3 -m json.tool "$TMP/body" 2>/dev/null || cat "$TMP/body"
else
  echo "(пустое тело)"
fi
