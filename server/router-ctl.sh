#!/bin/bash
# start | stop | restart | status of the slipstream router on this machine (pid in /tmp/vrouter.pid, log /tmp/vrouter.log)
#   router-ctl.sh start [router.py args, e.g. --config router.json]
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
PID=/tmp/vrouter.pid
LOG=/tmp/vrouter.log
running() { [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; }
stop() {
  if running; then
    kill "$(cat "$PID")"   # the router stops its models on exit
    for _ in $(seq 1 90); do running || break; sleep 1; done
  fi
  rm -f "$PID"
}
start() {
  running && { echo "router already running (pid $(cat $PID))"; return 0; }
  cd "$DIR"
  # the models' engine settings come from models.json / router.json only: a caller's VE_* (a test shell's fast-profile
  # switches, its arena) would reach every model the router starts (2026-10-21: balanced inherited VE_DS_DX3 and
  # failed to fit its arena)
  local v
  for v in $(compgen -e | grep '^VE_'); do unset "$v"; done
  # off CPU 19: the engines' comm proxy spins there (engine/src/comm/comm.cu PROXY_CORE); the children inherit this
  setsid nohup taskset -c 0-18 ~/slipstream-venv/bin/python router.py "$@" > $LOG 2>&1 < /dev/null &
  echo $! > "$PID"
  for _ in $(seq 1 60); do curl -s localhost:8080/health > /dev/null && { echo "router up (pid $(cat $PID))"; return 0; }; sleep 1; done
  echo "router failed to start"; tail -5 $LOG; return 1
}
case "${1:-}" in
  start) shift; start "$@" ;;
  stop) stop ;;
  restart) shift; stop; start "$@" ;;
  status) running && echo "running (pid $(cat $PID))" && curl -s localhost:8080/router/status || echo "not running" ;;
  *) echo "usage: $0 start|stop|restart|status [router.py args]"; exit 1 ;;
esac
