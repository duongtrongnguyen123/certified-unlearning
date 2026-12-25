#!/bin/zsh
# usage: wait_wave.sh <wave file>  : waits for every kernel listed in kaggle/<wave file>, pulls each when it ends
${0:A:h}/wait_pull.sh / $1
