#!/bin/bash
# espera a que el driver NVIDIA cree /dev/nvidia-uvm tras un reboot
for i in $(seq 120); do
  [ -e /dev/nvidia-uvm ] && nvidia-smi -L >/dev/null 2>&1 && exit 0
  sleep 1
done
exit 0
