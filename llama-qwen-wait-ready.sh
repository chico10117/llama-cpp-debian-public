#!/bin/bash
# espera a que llama-server termine de cargar el modelo antes de dar el servicio por arrancado
for i in $(seq 280); do
  curl -sf -o /dev/null http://127.0.0.1:11444/health && exit 0
  sleep 1
done
exit 1
