#!/usr/bin/env bash
# llama.cpp-inkling pipeline (macOS, Apple Silicon, Metal) on pure ggml-org/llama.cpp.
#
#   inkling/inkling.sh sync [ref]       fetch ggml-org/llama.cpp and merge ggml/master (or bXXXXX tag) into this branch
#   inkling/inkling.sh build            static Metal build of this checkout -> build-inkling/bin (stable path for apps)
#   inkling/inkling.sh check            op tests; with MODEL=<gguf>: speed and KLD against stock ggml-org of inkling/UPSTREAM
#   inkling/inkling.sh install server   build, then run llama-server as a login service (WebUI + OpenAI API):
#                                       MODELS_DIR=<dir> enables Router Mode (--models-dir); MODEL=<gguf> runs single-model mode;
#                                       HOST=0.0.0.0 opens it to your network over HTTPS, always behind an API key
#   inkling/inkling.sh uninstall server
set -euo pipefail

ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$ROOT"
OUT=$ROOT/build-inkling
BIN=$OUT/bin
UPSTREAM_REMOTE=ggml
UPSTREAM_URL=https://github.com/ggml-org/llama.cpp.git
LABEL=llama.cpp-inkling.server
PLIST=$HOME/Library/LaunchAgents/$LABEL.plist
KEYFILE=$HOME/.config/llama.cpp-inkling/api-key

die() { echo "error: $*" >&2; exit 1; }

cmake_build() { # <src> <build dir> <targets...>
  local src=$1 dir=$2; shift 2
  local fix=() # some Command Line Tools installs lack the libc++ headers: use the SDK's copy
  echo '#include <array>' | c++ -x c++ -fsyntax-only - 2>/dev/null ||
    fix=(-DCMAKE_CXX_FLAGS="-isystem $(xcrun --show-sdk-path)/usr/include/c++/v1")
  cmake -S "$src" -B "$dir" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON ${fix[@]+"${fix[@]}"} >/dev/null
  cmake --build "$dir" -j "$(sysctl -n hw.ncpu)" --target "$@" >/dev/null
}

cmd_sync() {
  local ref=${1:-}
  if git rev-parse -q --verify HEAD >/dev/null; then
    git diff --quiet HEAD || die "commit or stash your changes first"
  fi
  git remote get-url "$UPSTREAM_REMOTE" >/dev/null 2>&1 || git remote add "$UPSTREAM_REMOTE" "$UPSTREAM_URL"
  echo "==> fetch $UPSTREAM_REMOTE ($UPSTREAM_URL)"
  git fetch -q "$UPSTREAM_REMOTE" master --tags
  local target=${ref:-$UPSTREAM_REMOTE/master}
  git rev-parse -q --verify "$target^{commit}" >/dev/null || die "unknown upstream ref: $target"
  local label
  label=$(git describe --tags --exact-match --match 'b[0-9]*' "$target" 2>/dev/null || git rev-parse --short "$target")
  echo "==> merge $label ($target) into $(git branch --show-current)"
  git merge --no-edit -m "Merge ggml-org/llama.cpp $label" "$target" ||
    die "conflicts: fix them, 'git commit', then 'inkling/inkling.sh check'"
  echo "$label" > inkling/UPSTREAM
  git add inkling/UPSTREAM
  git diff --cached --quiet || git commit -q -m "inkling: upstream is ggml-org $label"
}

cmd_build() {
  echo "==> build (static, Metal) -> $BIN"
  mkdir -p "$OUT" && echo '*' > "$OUT/.gitignore"
  cmake_build . "$OUT" llama-server llama-cli llama-bench llama-perplexity test-backend-ops
  mkdir -p "$BIN"
  # rename into place (new inode), so a running llama-server is never overwritten in place
  for b in llama-server llama-cli llama-bench llama-perplexity; do
    cp "$OUT/bin/$b" "$BIN/.$b.new" && mv -f "$BIN/.$b.new" "$BIN/$b"
  done
  echo "$(cat inkling/UPSTREAM) + $(git rev-parse --short HEAD)" > "$BIN/VERSION"
  echo "==> $BIN: $(cat "$BIN/VERSION")"
}

cmd_check() {
  [ -x "$OUT/bin/test-backend-ops" ] || cmd_build
  echo "==> new ops, Metal vs CPU"
  INK_EVAL=1 "$OUT/bin/test-backend-ops" test -b MTL0 2>/dev/null | grep -E 'tests passed|FAIL'
  [ -n "${MODEL:-}" ] || { echo "(set MODEL=<path to the gguf> for the speed and KLD checks)"; return; }
  local up stock=$OUT/stock text=${TEXT:-$OUT/kld.txt} chunks=${CHUNKS:-32}
  up=$(cat inkling/UPSTREAM)
  git rev-parse -q --verify "$up^{commit}" >/dev/null || die "upstream ref $up not found locally; run 'git fetch $UPSTREAM_REMOTE master --tags'"
  # default text: this repo's own docs, frozen on first use so the CPU reference stays valid across releases
  [ -s "$text" ] || { cat README.md docs/*.md docs/*/*.md tools/*/README.md 2>/dev/null || true; } | head -c 100000 > "$text"
  if [ ! -d "$stock/src" ]; then
    git worktree add -q --detach "$stock/src" "$up"
  elif [ "$(git -C "$stock/src" rev-parse HEAD)" != "$(git rev-parse "$up^{commit}")" ]; then
    git -C "$stock/src" checkout -q --detach "$up"
  fi
  echo "==> build stock ggml-org $up"
  cmake_build "$stock/src" "$stock/build" llama-bench llama-perplexity
  local ref_logits=$stock/cpu-logits-$(basename "$MODEL").bin
  if [ ! -s "$ref_logits" ]; then
    echo "==> CPU reference logits ($chunks chunks, once per model)"
    "$stock/build/bin/llama-perplexity" -m "$MODEL" -ngl 0 -f "$text" --chunks "$chunks" --logits-file "$ref_logits" >/dev/null 2>&1
  fi
  echo "==> KLD vs CPU ($chunks chunks)"
  for b in "$stock/build/bin" "$OUT/bin"; do
    printf '%-8s ' "$([ "$b" = "$OUT/bin" ] && echo patched || echo stock)"
    ("$b/llama-perplexity" -m "$MODEL" -fa 1 -f "$text" --chunks "$chunks" --kl-divergence-base "$ref_logits" --kl-divergence 2>&1 || true) |
      grep -E 'Mean KLD|99% KLD|Same top' | tr '\n' ' '; echo
  done
  echo "==> alternating llama-bench (tg64)"
  for _ in 1 2; do for b in "$stock/build/bin" "$OUT/bin"; do
    printf '%-8s ' "$([ "$b" = "$OUT/bin" ] && echo patched || echo stock)"
    "$b/llama-bench" -m "$MODEL" -fa 1 -p 0 -n 64 -r 3 2>&1 | grep tg64 | awk -F'|' '{print $(NF-1), "tok/s"}'
  done; done
}

cmd_install() {
  [ "${1:-}" = server ] || die "usage: inkling.sh install server (with MODELS_DIR=<dir> or MODEL=<gguf>)"
  [ -n "${MODELS_DIR:-}" ] || [ -n "${MODEL:-}" ] || die "set MODELS_DIR=<dir> (Router Mode) or MODEL=<path to the gguf>"
  cmd_build
  local port=${PORT:-8080} host=${HOST:-127.0.0.1}
  mkdir -p "$(dirname "$PLIST")" "$HOME/Library/Logs" "$(dirname "$KEYFILE")"
  if [ ! -s "$KEYFILE" ]; then # one random key, readable only by you; delete the file and reinstall to rotate
    (umask 077; echo "sk-inkling-$(openssl rand -hex 32)" > "$KEYFILE")
  fi
  local dir scheme=http tls=() ca=()
  dir=$(dirname "$KEYFILE")
  if [ "$host" != 127.0.0.1 ]; then # off this Mac: HTTPS, so the key and the prompts never cross the network in clear
    scheme=https
    if [ ! -s "$dir/tls.pem" ]; then # self-signed, made once; delete tls.* and reinstall to renew
      printf '[req]\ndistinguished_name=dn\n[dn]\n[v3]\nsubjectAltName=DNS:%s.local,DNS:localhost,IP:127.0.0.1,IP:%s\nbasicConstraints=critical,CA:true\nkeyUsage=critical,digitalSignature,keyCertSign\nextendedKeyUsage=serverAuth\nsubjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid:always\n' \
        "$(scutil --get LocalHostName)" "$(ipconfig getifaddr en0 || ipconfig getifaddr en1 || echo 127.0.0.1)" > "$dir/tls.cnf"
      (umask 077; openssl ecparam -genkey -name prime256v1 -noout -out "$dir/tls.key")
      openssl req -x509 -new -key "$dir/tls.key" -days 825 -subj /CN=llama.cpp-inkling -config "$dir/tls.cnf" -extensions v3 -out "$dir/tls.pem"
    fi
    tls=(--ssl-key-file "$dir/tls.key" --ssl-cert-file "$dir/tls.pem")
    ca=(--cacert "$dir/tls.pem")
  fi
  local model_args=() mode_desc
  if [ -n "${MODELS_DIR:-}" ]; then
    [ -d "$MODELS_DIR" ] || die "MODELS_DIR does not exist: $MODELS_DIR"
    model_args=(--models-dir "$MODELS_DIR" --models-max "${MODELS_MAX:-1}")
    if [ -n "${IDLE_SLEEP:-}" ]; then
      model_args+=(--sleep-idle-seconds "$IDLE_SLEEP")
    fi
    mode_desc="Router Mode ($MODELS_DIR)"
  else
    [ -f "$MODEL" ] || die "MODEL does not exist: $MODEL"
    model_args=(-m "$MODEL" --alias "${ALIAS:-$(basename "$MODEL" .gguf)}")
    mode_desc="Single-Model Mode ($MODEL)"
  fi
  cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array>
    <string>$BIN/llama-server</string>$(for a in "${model_args[@]}"; do printf '<string>%s</string>' "$a"; done)
    <string>--host</string><string>$host</string><string>--port</string><string>$port</string>
    <string>--api-key-file</string><string>$KEYFILE</string>$(for a in ${tls[@]+"${tls[@]}"}; do printf '<string>%s</string>' "$a"; done)
    <string>-fa</string><string>on</string><string>-c</string><string>${CTX:-65536}</string>
    <string>--parallel</string><string>4</string><string>--kv-unified</string><string>--no-context-shift</string>
    <string>--jinja</string><string>--chat-template-kwargs</string><string>{"reasoning_effort": "${EFFORT:-high}"}</string>
  </array>
  <key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
  <key>StandardErrorPath</key><string>$HOME/Library/Logs/$LABEL.log</string>
</dict></plist>
EOF
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  for _ in $(seq 20); do launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || break; sleep 0.5; done # bootout is async
  launchctl bootstrap "gui/$(id -u)" "$PLIST"
  echo "==> waiting for llama-server ($mode_desc)"
  for _ in $(seq 120); do curl -fs ${ca[@]+"${ca[@]}"} "$scheme://127.0.0.1:$port/health" >/dev/null 2>&1 && break; sleep 1; done
  curl -fs ${ca[@]+"${ca[@]}"} "$scheme://127.0.0.1:$port/health" >/dev/null || die "not up, see ~/Library/Logs/$LABEL.log"
  echo "llama-server ($mode_desc), starts at login (log: ~/Library/Logs/$LABEL.log)"
  echo "  WebUI:        $scheme://127.0.0.1:$port/"
  echo "  OpenAI API:   $scheme://127.0.0.1:$port/v1"
  if [ "$host" != 127.0.0.1 ]; then
    local ip; ip=$(ipconfig getifaddr en0 || ipconfig getifaddr en1 || true)
    echo "  your network: https://${ip:-<this Mac IP>}:$port/  (API: /v1)  or  https://$(scutil --get LocalHostName).local:$port/"
    echo "  certificate:  $dir/tls.pem (public; clients trust this file)"
    echo "                $(openssl x509 -noout -fingerprint -sha256 -in "$dir/tls.pem")"
  fi
  echo "  API key:      cat $KEYFILE"
}

cmd_uninstall() {
  [ "${1:-}" = server ] || die "usage: inkling.sh uninstall server"
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "==> removed $LABEL"
}

case ${1:-} in
  sync|build|check|install|uninstall) c=$1; shift; "cmd_$c" "$@" ;;
  *) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
