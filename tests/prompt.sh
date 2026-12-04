#!/bin/sh
# The chat prompt must encode to the ids printed in the model's
# README-tokenizer.md for its worked example.   prompt.sh <q4> <vocab.q4t>
want="248045 8678 198 24342 286 4879 369 716 310 1496 13 248046 198 248045 846 198 7734 264 12654 709 310 10562 1330 10300 10278 11140 13 361 26003 29 248046 198 248045 74455 198 248068"
have=$("$1" -t "$2" -p "Write a Python function to merge two sorted linked lists. <think>" --dump-prompt | tr '\n' ' ' | sed 's/ $//')
if [ "$have" = "$want" ]; then echo "chat prompt: 36 ids match the README example"; echo PASS
else echo "chat prompt differs: $have"; echo FAIL; exit 1; fi
