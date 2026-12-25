#!/bin/zsh
# usage: wait_pull.sh <pattern> [wave file] ; waits until every kernel of wave.txt matching the pattern has ended, pulling each one as it ends
cd ${0:A:h}; L=(${=$(tr ' ' '\n' < ${2:-wave.txt} | grep "$1")}); typeset -A D; i=0
while (( ${#D} < ${#L} && i < 700 )); do for k in $L; do [[ -n ${D[$k]} ]] && continue; u=${k%%/*}; t=$(awk -v u=$u '$1==u{print $2}' "${KAGGLE_ACCOUNTS:?set KAGGLE_ACCOUNTS to a file with one username and token per line}")
  r=$(KAGGLE_USERNAME=$u KAGGLE_API_TOKEN=$t KAGGLE_CONFIG_DIR=/tmp/kaggle-none perl -e 'alarm 40; exec @ARGV' kaggle kernels status $k 2>/dev/null | grep -oE "COMPLETE|ERROR|CANCEL[A-Z_]*" | head -1); [[ -n $r ]] && { D[$k]=$r; echo "$k $r $(./pull.sh $k 2>/dev/null | tail -1)"; }; done; i=$((i+1)); sleep 60; done; echo "ended ${#D} of ${#L}"
