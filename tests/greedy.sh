#!/bin/sh
# Greedy generation from the first ten fixture tokens must reproduce the
# reference continuation.   greedy.sh "<q4 command>" <weights.q4w> <fixture_dir>
prompt=$(head -10 "$3/tokens.txt" | tr '\n' ' ')
want=$(cat "$3/greedy.txt")
have=$($1 -m "$2" --tokens "$prompt" -n 24 --temp 0 --print-ids 2>/dev/null)
if [ "$have" = "$want" ]; then
    echo "greedy generation $2: $(echo "$have" | wc -l) tokens match"
    echo PASS
else
    echo "greedy generation $2: differs from $3/greedy.txt"
    echo FAIL
    exit 1
fi
