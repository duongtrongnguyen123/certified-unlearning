#!/bin/zsh
# pull_wave.sh wave files... : one look, pulls finished kernels that are not on disk yet (light: no waiting loop)
cd ${0:A:h}
./st.sh $@ | sort | while read k s; do if [[ $s == COMPLETE || $s == ERROR ]] && [[ ! -d ../results/${k#*/} ]]; then echo "$k $s $(./pull.sh $k 2>/dev/null </dev/null | tail -1)"; else echo "$k $s"; fi; done
