# -*- coding: utf-8 -*-
"""Конфигурация объектов (озёр/водохранилищ) для задачи I."""

SITES = {
    "american_falls": {
        "id": "american_falls",
        "name_ru": "Американ-Фоллс",
        "name_en": "American Falls Reservoir",
        "subtitle": "American Falls Reservoir, Айдахо, США",
        # WGS84 bbox вокруг водохранилища с запасом ~4 км по краям
        "aoi_wgs84": (-112.941081, 42.733254, -112.551556, 43.090083),
        "utm": "EPSG:32612",
        "landsat_path": "039",
        "landsat_row": "030",
        "s2_tile": "12TUN",
        "res": {"landsat": 30, "s2": 20},
    },
}
