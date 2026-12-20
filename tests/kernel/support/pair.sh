#!/bin/bash
# Two processes on one GPU, started together; the measured loops begin when both are warm.
#   bash tests/kernel/support/pair.sh <name> "<arguments of process A>" "<arguments of process B>"
# A and B are argument lists of share.py.  A is the measured process (role zmoe); B is the partner ("idle": A alone).
# Both logs are printed at the end.  TMO: seconds before a process is stopped (default 900).  TAILN: lines kept of
# a log (default 40).
NAME=$1; A=$2; B=$3
D=$(dirname "$0")
S=$(mktemp -d)
( timeout ${TMO:-900} python $D/share.py $B --tag B --ready $S/b --wait $S/a --stop $S/stop 2>&1 | grep -v "DEBUG \|INFO " | tail -${TAILN:-40} > "$S/$NAME.b.log" ) &
( timeout ${TMO:-900} python $D/share.py $A --tag A --ready $S/a --wait $S/b --stop $S/stop 2>&1 | grep -v "DEBUG \|INFO " | tail -${TAILN:-40} > "$S/$NAME.a.log" )
touch $S/stop
wait
echo "== $NAME: A = $A | B = $B"; cat "$S/$NAME.a.log" "$S/$NAME.b.log"
rm -rf "$S"
