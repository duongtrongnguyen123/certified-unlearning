#!/bin/zsh
# st.sh wave files... : status of every kernel
cd ${0:A:h}
for f in $@; do for k in ${=$(cat $f)}; do u=${k%%/*}; t=$(awk -v u=$u '$1==u{print $2}' "${KAGGLE_ACCOUNTS:?set KAGGLE_ACCOUNTS to a file with one username and token per line}"); (echo "$k $(KAGGLE_USERNAME=$u KAGGLE_API_TOKEN=$t KAGGLE_CONFIG_DIR=/tmp/kaggle-none kaggle kernels status $k 2>&1 | grep -oE 'QUEUED|RUNNING|COMPLETE|ERROR|CANCEL[A-Z_]*' | head -1)") & done; done; wait
