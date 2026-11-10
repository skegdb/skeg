#!/bin/sh
# The skeg quickstart through skeg-cli.
#
#     sh quickstart.sh write    create the index, add, search, update, delete
#     sh quickstart.sh check    after a restart: everything is still there
#
# skeg-cli reads its connection settings from the environment itself:
# SKEG_CLIENT__ADDR (IP:PORT, default here 127.0.0.1:6379), SKEG_CLIENT__USER
# and SKEG_CLIENT__PASSWORD_FILE.
set -eu
export LC_ALL=C  # awk writes and reads decimal points, whatever the locale
export SKEG_CLIENT__ADDR="${SKEG_CLIENT__ADDR:-127.0.0.1:6379}"
: "${SKEG_CLIENT__USER:?set SKEG_CLIENT__USER}" "${SKEG_CLIENT__PASSWORD_FILE:?set SKEG_CLIENT__PASSWORD_FILE}"
STATE=quickstart.incarnation
step=${1:-}

fail() { echo "$step failed: $1" >&2; exit 1; }

# Vector i: 1.0 at position i mod 8, and 0.01, 0.02, ... elsewhere.
vec() {
  awk -v i="$1" 'BEGIN { s = "["; for (j = 0; j < 8; j++) s = s (j ? "," : "") (j == i % 8 ? "1.0" : (j + 1) / 100); print s "]" }'
}

# The values of a vector, one per field, as six significant digits.
values() { tr -d '[]' | tr ',' '\n' | awk '{ printf "%.6g ", $1 }'; }

# expect_ids QUERY FILTER IDS: the ids a filtered search finds, sorted.
expect_ids() {
  out=$(skeg-cli vector search docs --vector "$(vec "$1")" --k 10 --filter "$2") || fail "search $2"
  got=$(printf '%s\n' "$out" | tail -n +2 | cut -f1 | sort -n | tr '\n' ' ')
  [ "$got" = "$3 " ] || fail "$2: got [$got], expected [$3]"
  echo "$2 -> [$(echo "$3" | sed 's/ /, /g')]"
}

write() {
  skeg-cli index create docs --dim 8 --kind tq2 --backend disk --persistence durable > /dev/null || fail "create docs"
  info=$(skeg-cli index describe docs) || fail "describe docs"
  printf '%s\n' "$info" | grep -qx 'persistence: durable' || fail "the index is not durable"
  echo "created index docs: dim 8, tq2, disk, durable"

  for i in 1 2 3 4 5 6; do
    if [ $((i % 2)) = 1 ]; then lang=en; else lang=it; fi
    skeg-cli vector put docs "$i" --vector "$(vec "$i")" --payload "lang=$lang year=$((2018 + i))" > /dev/null || fail "put $i"
  done
  echo "added vectors 1-6"

  expect_ids 2 "lang = it" "2 4 6"
  expect_ids 5 "year >= 2023" "5 6"

  # With --payload, writing an existing id replaces its vector and its
  # payload; without it, the old payload stays.
  skeg-cli vector put docs 3 --vector "$(vec 7)" --payload "lang=it year=2030" > /dev/null || fail "update 3"
  [ "$(skeg-cli vector delete docs 4)" = "deleted docs 4" ] || fail "delete 4"
  echo "updated vector 3, deleted vector 4"
  expect_ids 2 "lang = it" "2 3 6"

  printf '%s\n' "$info" | sed -n 's/^incarnation: //p' > "$STATE"
  echo "incarnation saved to $STATE"
}

check() {
  info=$(skeg-cli index describe docs) || fail "index docs not found"
  saved=$(cat "$STATE" 2>/dev/null || true)
  [ "$(printf '%s\n' "$info" | sed -n 's/^incarnation: //p')" = "$saved" ] || fail "the incarnation changed"
  echo "index docs adopted: same incarnation as before the restart"

  [ "$(skeg-cli vector get docs 1 | values)" = "$(vec 1 | values)" ] || fail "vector 1"
  [ "$(skeg-cli vector get docs 3 | values)" = "$(vec 7 | values)" ] || fail "vector 3"
  [ "$(skeg-cli vector get docs 4)" = "(absent)" ] || fail "vector 4"
  echo "vector 3 holds its update, vector 4 is gone"

  out=$(skeg-cli vector search docs --vector "$(vec 3)" --k 10 --filter "lang = it" --with-payload) || fail "search"
  [ "$(printf '%s\n' "$out" | awk -F '\t' '$1 == 3 { print $3 }')" = '"lang=it year=2030"' ] || fail "payload of 3"
  [ "$(printf '%s\n' "$out" | awk -F '\t' '$1 == 2 { print $3 }')" = '"lang=it year=2020"' ] || fail "payload of 2"
  expect_ids 3 "lang = it" "2 3 6"
  echo "vector 3 has lang=it year=2030"
  expect_ids 1 "lang = en" "1 5"
  out=$(skeg-cli vector search docs --vector "$(vec 4)" --k 10) || fail "search"
  printf '%s\n' "$out" | tail -n +2 | cut -f1 | grep -qx 4 && fail "vector 4 is still found"
  return 0
}

case "$step" in
  write | check) ;;
  *) echo "usage: sh quickstart.sh write|check" >&2; exit 2 ;;
esac
echo "server $SKEG_CLIENT__ADDR, user $SKEG_CLIENT__USER"
"$step"
echo "$step ok"
