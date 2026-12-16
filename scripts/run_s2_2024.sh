#!/usr/bin/env bash
# Кросс-проверка Sentinel-2 за 2024 год (тайл 12TUN, 20 м).
# Запускает 12 процессов по месяцам параллельно (после завершения Landsat-прогонов).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
ZONE=data/derived/masks/reservoir_zone.tif
for m in $(seq -w 1 12); do
  tag="s2_2024_m${m}"
  nohup systemd-inhibit --what=idle --mode=block \
    "$PY" -u src/pipeline.py --site american_falls \
    --start "2024-${m}" --end "2024-${m}" --sensors s2 --tag "$tag" \
    --zone "$ZONE" --maps > "logs/${tag}.nohup" 2>&1 < /dev/null &
  echo "launched $tag pid=$!"
done
