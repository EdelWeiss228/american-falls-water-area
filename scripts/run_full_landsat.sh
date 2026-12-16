#!/usr/bin/env bash
# Полный ряд Landsat (Landsat 4/5/7/8/9) по American Falls, 1982–2026.
# Запускает 10 параллельных процессов (по диапазонам лет) в фоне через nohup.
# Требует собранное окружение .venv и собранную зону QC data/derived/masks/reservoir_zone.tif.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
ZONE=data/derived/masks/reservoir_zone.tif

chunks=(
  "1982-01 1989-12 full_p1_1982_1989"
  "1990-01 1995-12 full_p2_1990_1995"
  "1996-01 2000-12 full_p3_1996_2000"
  "2001-01 2004-12 full_p4_2001_2004"
  "2005-01 2008-12 full_p5_2005_2008"
  "2009-01 2012-12 full_p6_2009_2012"
  "2013-01 2016-12 full_p7_2013_2016"
  "2017-01 2020-12 full_p8_2017_2020"
  "2021-01 2023-12 full_p9_2021_2023"
  "2024-01 2026-12 full_p10_2024_2026"
)

for spec in "${chunks[@]}"; do
  read -r start end tag <<< "$spec"
  nohup systemd-inhibit --what=idle --mode=block \
    "$PY" -u src/pipeline.py --site american_falls \
    --start "$start" --end "$end" --sensors landsat --tag "$tag" \
    --zone "$ZONE" --maps > "logs/${tag}.nohup" 2>&1 < /dev/null &
  echo "launched $tag ($start..$end) pid=$!"
done
