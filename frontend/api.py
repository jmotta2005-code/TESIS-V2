"""Cliente HTTP del backend."""
import os

import requests

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    pass


def _ok(r):
    if not r.ok:
        try:
            detalle = r.json().get("detail", r.text)
        except Exception:  # noqa: BLE001
            detalle = r.text
        raise ApiError(detalle)
    return r


def config():
    return _ok(requests.get(f"{API_URL}/config", timeout=15)).json()


def hojas(nombre, contenido):
    r = requests.post(f"{API_URL}/hojas", files={"archivo": (nombre, contenido)}, timeout=300)
    return _ok(r).json()["hojas"]


def hojas_ruta(ruta):
    r = requests.post(f"{API_URL}/hojas_ruta", json={"ruta": ruta}, timeout=120)
    return _ok(r).json()["hojas"]


def tif_info(ruta):
    r = requests.post(f"{API_URL}/tif_info", json={"ruta": ruta}, timeout=180)
    return _ok(r).json()


def crear_dataset(fx, fy, hoja_x=None, hoja_y=None):
    files = {"archivo_x": (fx.name, fx.getvalue()), "archivo_y": (fy.name, fy.getvalue())}
    data = {}
    if hoja_x:
        data["hoja_x"] = hoja_x
    if hoja_y:
        data["hoja_y"] = hoja_y
    return _ok(requests.post(f"{API_URL}/datasets", files=files, data=data, timeout=300)).json()


def crear_dataset_desde_rutas(ruta_x, ruta_y, hoja_x=None, hoja_y=None):
    data = {"ruta_x": ruta_x, "ruta_y": ruta_y}
    if hoja_x:
        data["hoja_x"] = hoja_x
    if hoja_y:
        data["hoja_y"] = hoja_y
    r = requests.post(f"{API_URL}/datasets/desde_rutas", json=data, timeout=None)
    return _ok(r).json()


def preparar(did, cfg):
    return _ok(requests.post(f"{API_URL}/datasets/{did}/preparar", json=cfg, timeout=120)).json()


def fuga(did, cfg):
    return _ok(requests.post(f"{API_URL}/datasets/{did}/fuga", json=cfg, timeout=600)).json()


def entrenar(did, cfg):
    return _ok(requests.post(f"{API_URL}/datasets/{did}/entrenar", json=cfg, timeout=None)).json()


def descargar_modelo(mid):
    return _ok(requests.get(f"{API_URL}/modelos/{mid}/descargar", timeout=120)).content


def predecir(mid, nombre, contenido):
    r = requests.post(f"{API_URL}/modelos/{mid}/predecir",
                      files={"archivo": (nombre, contenido)}, timeout=300)
    return _ok(r).json()


def predecir_varios(mid, archivos):
    files = []
    for a in archivos:
        a.seek(0)
        files.append(("archivos", (a.name, a)))
    r = requests.post(f"{API_URL}/modelos/{mid}/predecir_varios", files=files, timeout=None)
    return _ok(r).json()


def predecir_carpeta(mid, ruta):
    r = requests.post(f"{API_URL}/modelos/{mid}/predecir_carpeta", json={"ruta": ruta}, timeout=None)
    return _ok(r).json()


def descargar_prediccion(nombre):
    """Descarga el CSV de una predicción grande servido desde el disco del backend."""
    r = requests.get(f"{API_URL}/predicciones/{nombre}", timeout=None)
    return _ok(r).content
