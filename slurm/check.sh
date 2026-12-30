#!/bin/bash
# First login: what this cluster offers.  bash slurm/check.sh
# Changes nothing. The last step queues a two-minute job that prints the GPU model, so you don't have to wait for it.
cd "$(dirname "${BASH_SOURCE[0]}")/.." && source slurm/common.sh
echo "== partitions";  sinfo -a -o "%P %N %G %c %m %l %D %t"
echo "== gpu limits";  scontrol show partition gpu | grep -E "MaxTime|DefaultTime|AllowQos|QoS|MaxNodes|State|TRES"
sacctmgr -P show qos gpu format=name,maxwall,maxtrespu,maxjobspu,maxsubmitpu
echo "== my account";  sacctmgr -P show assoc user="$USER" format=account,partition,qos
echo "== tools";       for t in uv ffmpeg ffprobe python3 git; do printf '%s: %s\n' "$t" "$(command -v $t || echo missing)"; done
echo "== scratch";     mkdir -p "$WORK" && df -h "$WORK" | tail -1
echo "== gpu nodes";   sinfo -p gpu -N -o "%N %G %f %t"
echo "== gpu model";   mkdir -p logs && sbatch --partition=gpu --qos=gpu --gpus=1 --cpus-per-task=1 --mem=2G --time=00:02:00 \
    --job-name=gpu-check --output=logs/gpu-check.out --wrap nvidia-smi && echo "When it has run: cat logs/gpu-check.out"
