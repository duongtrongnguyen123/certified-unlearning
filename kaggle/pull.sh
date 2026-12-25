#!/bin/zsh
# usage: pull.sh user/slug  -> results/<slug>/
j=$1; u=${j%%/*}; d=${0:A:h:h}/results/${j##*/}; mkdir -p $d
t=$(awk -v u=$u '$1==u{print $2}' "${KAGGLE_ACCOUNTS:?set KAGGLE_ACCOUNTS to a file with one username and token per line}")
KAGGLE_USERNAME=$u KAGGLE_API_TOKEN=$t KAGGLE_CONFIG_DIR=/tmp/kaggle-none kaggle kernels output $j -p $d --file-pattern ".*\.(jsonl|log)$" 2>&1 | grep -v outdated | tail -1
rm -f $d/*.pt(N)
echo "rows $(cat $d/*.jsonl | wc -l) errors $(cat $d/*.jsonl | grep -c '"error"')"
