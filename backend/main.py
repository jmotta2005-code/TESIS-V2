"""API del entrenador de Random Forest.

Ejecutar (desde la carpeta backend):
    uvicorn main:app --reload --port 8000
Documentación interactiva: http://127.0.0.1:8000/docs
"""
import io
import json
import math
import re
import tempfile
import uuid
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

import indices
import ml_core as ml

app = FastAPI(title="Random Forest Trainer API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Estado en memoria (suficiente para uso personal; se pierde al reiniciar).
DATASETS: dict = {}
MODELOS: dict = {}


# ------------------------------------------------------------------ helpers
def limpio(o):
    """Hace serializable cualquier estructura (NaN -> None, numpy -> python)."""
    if isinstance(o, dict):
        return {str(k): limpio(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [limpio(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if o is None or isinstance(o, (str, bool, int)):
        return o
    return str(o)


def a_json(df: pd.DataFrame):
    return json.loads(df.to_json(orient="records"))


COLS_X = ("x", "lon", "long", "longitud", "easting", "este", "coord_x", "coordenada_x")
COLS_Y = ("y", "lat", "latitud", "northing", "norte", "coord_y", "coordenada_y")


def _natural(s: str):
    return [int(t) if t.isdigit() else str(t).lower() for t in re.split(r"(\d+)", s or "")]


def _detectar_coord(columnas, candidatas):
    for c in columnas:
        if str(c).strip().lower() in candidatas:
            return c
    return None


def _num(v):
    """Convierte valores con separadores de miles (p. ej. -7.212.847.6) a número."""
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    v = str(v).strip().replace(" ", "")
    if v == "" or v.lower() in ("nan", "none", "null"):
        return np.nan
    try:
        return float(v)
    except ValueError:
        pass
    if "," in v and "." in v:
        if v.rfind(",") > v.rfind("."):
            v = v.replace(".", "").replace(",", ".")
        else:
            v = v.replace(",", "")
    elif "," in v:
        v = v.replace(",", "") if v.count(",") > 1 else v.replace(",", ".")
    elif v.count(".") > 1:
        v = v.replace(".", "")
    try:
        return float(v)
    except ValueError:
        return np.nan


def _norm_nombre(c) -> str:
    return str(c).strip().upper().replace(" ", "")


def _leer_tif_bytes(contenido: bytes):
    """Convierte los bytes de un GeoTIFF a (dataframe, meta)."""
    from rasterio.io import MemoryFile

    with MemoryFile(contenido) as memfile:
        with memfile.open() as src:
            return ml._tif_desde_dataset(src)


def _leer_fuentes(fuentes, features=None):
    """Lee y concatena varios CSV/Excel/GeoTIFF, deduplicando y ordenando por coordenadas.

    ``fuentes`` es una lista de pares ``(nombre, leer)`` donde ``leer`` es una
    función sin argumentos que devuelve los bytes del archivo. Se leen de uno en
    uno, así no se tienen todos los archivos en memoria a la vez.

    Si se pasan ``features`` (las variables del modelo), de cada archivo se
    conservan solo las coordenadas, las bandas espectrales y esas features, para
    no cargar en memoria columnas que no se van a usar (clave con muchos CSV).

    Devuelve ``(datos, malla)``, donde ``malla`` describe la rejilla si la fuente
    fue un GeoTIFF (para poder dibujarlo como ráster) y es ``None`` si no lo fue.
    """
    permitidas_norm = set(indices.BANDAS)
    if features is not None:
        permitidas_norm |= {_norm_nombre(f) for f in features}

    frames = []
    malla = None
    for nombre, leer in sorted(fuentes, key=lambda x: _natural(x[0])):
        try:
            contenido = leer()
            try:
                if str(nombre).lower().endswith((".tif", ".tiff")):
                    df, meta = _leer_tif_bytes(contenido)
                    if len(fuentes) == 1:
                        malla = meta
                else:
                    df = ml.leer_archivo(contenido, nombre)
            finally:
                # Liberar los bytes antes de seguir: con un TIFF grande, mantener
                # el buffer y el DataFrame a la vez duplica el pico de memoria.
                del contenido
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"No se pudo leer '{nombre}': {e}")
        if features is not None:
            col_x = _detectar_coord(df.columns, COLS_X)
            col_y = _detectar_coord(df.columns, COLS_Y)
            extra = {c for c in (col_x, col_y) if c is not None}
            mantener = [c for c in df.columns
                        if _norm_nombre(c) in permitidas_norm or c in extra]
            if mantener:
                df = df[mantener]
        frames.append(df)

    if not frames:
        raise HTTPException(400, "No se recibió ningún archivo.")
    datos = pd.concat(frames, ignore_index=True, copy=False)
    del frames
    col_x = _detectar_coord(datos.columns, COLS_X)
    col_y = _detectar_coord(datos.columns, COLS_Y)
    if col_x is not None and col_y is not None:
        try:
            datos[col_x] = datos[col_x].map(_num)
            datos[col_y] = datos[col_y].map(_num)
            # Deduplicar solo por coordenadas: evita la copia completa de
            # drop_duplicates() sobre toda la tabla (causa del MemoryError).
            datos = datos.drop_duplicates(subset=[col_x, col_y], keep="first")
            datos = datos.sort_values([col_y, col_x], kind="stable").reset_index(drop=True)
        except Exception:  # noqa: BLE001
            pass
    return datos, malla


EXTENSIONES = (".csv", ".xlsx", ".xls", ".tif", ".tiff")

# Filas por lote al predecir: acota el pico de memoria del preprocesador.
LOTE_PRED = 250_000


def _leer_upload(a) -> bytes:
    a.file.seek(0)
    return a.file.read()


def _fuentes_upload(archivos) -> list:
    return [(a.filename, lambda a=a: _leer_upload(a)) for a in archivos]


def _fuentes_carpeta(ruta: str) -> list:
    p = Path(ruta).expanduser()
    if not p.exists() or not p.is_dir():
        raise HTTPException(400, f"La carpeta no existe o no es un directorio: {ruta}")
    archivos = sorted(f for f in p.iterdir()
                      if f.is_file() and f.suffix.lower() in EXTENSIONES)
    if not archivos:
        raise HTTPException(400, f"No se encontraron archivos {', '.join(EXTENSIONES)} en: {ruta}")
    return [(f.name, f.read_bytes) for f in archivos]


def _faltan_features(m: dict, columnas) -> list:
    """Completa las features que falten y avisa de las que no se pueden reconstruir.

    Si el modelo espera una banda atmosférica (B1, B9, B10) que el archivo no
    trae, se rellena con NaN y el imputador del pipeline la sustituye por la
    mediana: son bandas que el sistema ya no usa. Cualquier otra banda ausente
    que sí intervenga en un índice espectral es un error real.

    Devuelve la lista de columnas añadidas.
    """
    faltan = [c for c in m["features"] if c not in columnas]
    if not faltan:
        return []

    usadas_en_indices = {b for _n, (req, _f) in indices.FORMULAS.items() for b in req}
    reconstruibles, imposibles = [], []
    for c in faltan:
        banda = _norm_nombre(c)
        sobran = banda in indices.BANDAS_IGNORADAS or banda not in usadas_en_indices
        (reconstruibles if sobran else imposibles).append(c)
    if imposibles:
        raise HTTPException(
            400,
            f"El archivo no trae bandas que sí usan los índices espectrales: {imposibles}. "
            f"Tiene: {sorted(str(c) for c in columnas if _norm_nombre(c) in indices.BANDAS)}. "
            "Vuelve a exportar esas bandas o entrena un modelo sin ellas."
        )
    return reconstruibles


def _predecir_tif(m: dict, ruta) -> dict:
    """Predice un GeoTIFF grande por bloques, sin materializar la tabla completa.

    Dos ahorros clave con un ráster real:

    - Se procesa ventana a ventana, nunca el DataFrame completo (16 M de píxeles ×
      34 variables no caben en 8 GB de RAM).
    - Se descartan los píxeles **sin datos**. En un recorte de Sentinel-2 el 87%
      del rectángulo suele estar fuera de la cuenca, con NaN en todas las bandas;
      predecirlos gasta tiempo y memoria para nada y llenaría el CSV de ruido.

    El CSV se escribe en streaming a un archivo temporal en lugar de construirse
    como una cadena en memoria.
    """
    import rasterio

    with rasterio.open(ruta) as src:
        n_pix = src.height * src.width
        malla = {"crs": str(src.crs) if src.crs else None, "res": list(src.res),
                 "filas": src.height, "columnas": src.width,
                 "bounds": list(src.bounds)}
        col_pred = f"prediccion_{m['target']}"
        bandas_norm = {_norm_nombre(b) for b in indices.BANDAS}

        xs = np.empty(n_pix, dtype="float64")
        ys = np.empty(n_pix, dtype="float64")
        preds = np.empty(n_pix, dtype="float32")
        # Rejilla para dibujar el mapa: NaN fuera de la cuenca, predicción dentro.
        rejilla = np.full(n_pix, np.nan, dtype="float32")
        tmp = Path(tempfile.mkstemp(suffix=".csv", prefix="prediccion_")[1])
        try:
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                f.write(f"x,y,{col_pred}\n")
                pos = 0
                descartados = 0
                for df, inicio, total in ml.bloques_tif(src):
                    # Píxeles con todas las bandas vacías: no hay nada que predecir.
                    cols_banda = [c for c in df.columns if _norm_nombre(c) in bandas_norm]
                    vacios = df[cols_banda].isna().all(axis=1).to_numpy()
                    n_filas = len(df)
                    if vacios.any():
                        df = df.loc[~vacios]
                        descartados += int(vacios.sum())
                        if df.empty:
                            continue
                    df, _ = indices.agregar_indices_espectrales(df)
                    for c in _faltan_features(m, df.columns):
                        df[c] = np.nan  # el imputador del pipeline la rellena
                    pred = _predecir_lotes(m, df)
                    fin = pos + len(df)
                    xs[pos:fin] = df["x"].to_numpy()
                    ys[pos:fin] = df["y"].to_numpy()
                    preds[pos:fin] = pred
                    # Cada píxel válido ocupa su posición en la rejilla.
                    validos = np.zeros(n_filas, dtype=bool)
                    validos[~vacios] = True
                    rejilla[inicio:inicio + n_filas][validos] = pred
                    pd.DataFrame({"x": xs[pos:fin], "y": ys[pos:fin],
                                  col_pred: preds[pos:fin]}).to_csv(
                        f, index=False, header=False, chunksize=50_000)
                    pos = fin
                    del df, pred

            if pos == 0:
                raise HTTPException(400, "Ningún píxel del GeoTIFF tiene datos en las bandas.")
            n_val = pos
            preview = pd.DataFrame({"x": xs[:50], "y": ys[:50], col_pred: preds[:50]})
            return {
                "preview": a_json(preview),
                "csv_path": str(tmp),
                "csv_bytes": tmp.stat().st_size,
                "n_filas": int(n_val),
                "pixeles_totales": int(n_pix),
                "pixeles_vacios": int(descartados),
                "malla": malla,
                "rejilla": _rejilla_a_lista(rejilla, malla),
                "estadisticas": {
                    "min": float(np.nanmin(preds[:n_val])),
                    "max": float(np.nanmax(preds[:n_val])),
                    "media": float(np.nanmean(preds[:n_val])),
                    "mediana": float(np.nanmedian(preds[:n_val])),
                },
            }
        except Exception:
            import gc
            gc.collect()  # el archivo ya está cerrado: libera el handle antes de borrar
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def _rejilla_a_lista(rejilla, malla):
    """Serializa la rejilla para dibujar, recortada al área con datos.

    El rectángulo del GeoTIFF suele incluir grandes zonas vacías alrededor de la
    cuenca (aquí el 87% de los píxeles). Si se dibuja el rectángulo completo, el
    área de interés queda aplastada en una esquina. Se recorta a la caja que
    contiene datos y se devuelve su extensión en **coordenadas reales**, para que
    los ejes del mapa sean x/y del ráster.
    """
    filas, columnas = malla["filas"], malla["columnas"]
    rejilla = rejilla.reshape(filas, columnas)

    con_datos = ~np.isnan(rejilla)
    filas_ok = np.where(con_datos.any(axis=1))[0]
    cols_ok = np.where(con_datos.any(axis=0))[0]
    if filas_ok.size == 0:
        return None
    r0, r1 = int(filas_ok.min()), int(filas_ok.max()) + 1
    c0, c1 = int(cols_ok.min()), int(cols_ok.max()) + 1
    recorte = rejilla[r0:r1, c0:c1]

    # Extensión en coordenadas del ráster (bounds = left, bottom, right, top).
    izq, abajo, der, arriba = malla["bounds"]
    dx = (der - izq) / columnas
    dy = (arriba - abajo) / filas
    extent = [izq + c0 * dx, izq + c1 * dx, arriba - r1 * dy, arriba - r0 * dy]

    alto, ancho = recorte.shape
    paso = max(1, max(alto, ancho) // 1200)
    if paso > 1:
        recorte = recorte[: alto // paso * paso, : ancho // paso * paso]
        recorte = recorte.reshape(alto // paso, paso, ancho // paso, paso)
        with np.errstate(all="ignore"):
            recorte = np.nanmean(recorte, axis=(1, 3))
    return {"datos": _sin_nan(recorte), "filas": recorte.shape[0],
            "columnas": recorte.shape[1], "paso": paso, "extent": extent}


def _sin_nan(a):
    """Convierte NaN a None para que el JSON sea válido, redondeando."""
    return np.where(np.isnan(a), None, np.round(a, 3)).tolist()


def _predecir_lotes(m: dict, df: pd.DataFrame):
    """Predice un DataFrame por lotes, acotando el pico de memoria de sklearn."""
    lotes = []
    try:
        for i in range(0, len(df), LOTE_PRED):
            lotes.append(m["pipeline"].predict(
                ml.preparar_X(df.iloc[i:i + LOTE_PRED][m["features"]])))
    except ValueError as e:
        if "columns are missing" not in str(e):
            raise
        raise HTTPException(
            400,
            "El modelo entrenado y este archivo no comparten las mismas variables. "
            f"El modelo espera {len(m['features'])}; el archivo entrega {len(df.columns)}. "
            "Suele pasar al predecir con un modelo entrenado con otro export: "
            "vuelve a entrenar con este mismo archivo."
        )
    return np.concatenate(lotes) if lotes else np.array([])


def _predecir_df(m: dict, df: pd.DataFrame, malla: Optional[dict] = None) -> dict:
    df, _ = indices.agregar_indices_espectrales(df)
    for c in _faltan_features(m, df.columns):
        df[c] = np.nan  # el imputador del pipeline la rellena
    col_pred = f"prediccion_{m['target']}"
    col_x = _detectar_coord(df.columns, COLS_X)
    col_y = _detectar_coord(df.columns, COLS_Y)
    coord_cols = [c for c in (col_x, col_y) if c is not None]

    try:
        preds = _predecir_lotes(m, df)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"No se pudo predecir: {e}")

    # Salida ligera: coordenadas + predicción (evita copiar toda la tabla y reduce
    # mucho el tamaño del CSV que se envía al frontend).
    salida = df[coord_cols].copy() if coord_cols else pd.DataFrame(index=df.index)
    salida[col_pred] = preds
    return limpio({"preview": a_json(salida.head(50)), "csv": salida.to_csv(index=False),
                   "n_filas": len(salida), "malla": malla})


def _armar_dataset(df_x: pd.DataFrame, df_y: pd.DataFrame) -> dict:
    """Calcula índices, guarda el dataset en memoria y devuelve su descripción."""
    df_x, idx_x = indices.agregar_indices_espectrales(df_x)
    df_y, idx_y = indices.agregar_indices_espectrales(df_y)
    did = uuid.uuid4().hex
    DATASETS[did] = {"x": df_x, "y": df_y}
    return {
        "dataset_id": did,
        "filas_x": len(df_x), "filas_y": len(df_y),
        "columnas_x": list(map(str, df_x.columns)),
        "columnas_y": list(map(str, df_y.columns)),
        "indices_agregados_x": idx_x,
        "indices_agregados_y": idx_y,
        "preview_x": a_json(df_x.head(10)),
        "preview_y": a_json(df_y.head(10)),
    }


# ------------------------------------------------------------------ esquemas
class PrepConfig(BaseModel):
    col_objetivo: str
    col_id: Optional[str] = None
    temporal: bool = False
    col_tiempo: Optional[str] = None
    excluir_tiempo: bool = True
    excluir: list = []
    auto_excl: bool = True
    umbral_card: int = 30
    modo_card: str = "agrupar"  # "agrupar" | "excluir"
    quitar_dup: bool = True


class FugaReq(PrepConfig):
    es_clf: bool
    random_state: int = 42


class TrainConfig(PrepConfig):
    es_clf: bool
    random_state: int = 42
    test_size: float = 0.2
    n_splits: int = 5
    scoring: str
    class_weight: Optional[str] = None
    search_mode: str = "Ninguna"  # "Ninguna" | "Aleatoria" | "Rejilla"
    n_iter: int = 20
    usar_perm: bool = True
    top_n: int = 20
    rf_params: dict


class CarpetaReq(BaseModel):
    ruta: str



def _datos(did: str, cfg: PrepConfig):
    ds = DATASETS.get(did)
    if ds is None:
        raise HTTPException(404, "Dataset no encontrado. Vuelve a subir los archivos.")
    try:
        return ml.preparar_datos(ds["x"], ds["y"], cfg.model_dump())
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))


# ----------------------------------------------------------------- endpoints
@app.get("/config")
def config():
    combos = int(np.prod([len(v) for v in ml.ESPACIO_REJILLA.values()]))
    return {"clf_scoring": ml.CLF_SCORING, "reg_scoring": ml.REG_SCORING, "combos_rejilla": combos}


@app.post("/hojas")
def hojas(archivo: UploadFile = File(...)):
    try:
        return {"hojas": ml.hojas_excel(archivo.file.read(), archivo.filename)}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"No se pudo leer '{archivo.filename}': {e}")


@app.post("/datasets")
def crear_dataset(
    archivo_x: UploadFile = File(...),
    archivo_y: UploadFile = File(...),
    hoja_x: Optional[str] = Form(None),
    hoja_y: Optional[str] = Form(None),
):
    try:
        df_x = ml.leer_archivo(archivo_x.file.read(), archivo_x.filename, hoja_x)
        df_y = ml.leer_archivo(archivo_y.file.read(), archivo_y.filename, hoja_y)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"No se pudo leer el archivo: {e}")
    return _armar_dataset(df_x, df_y)


class RutasReq(BaseModel):
    ruta_x: str
    ruta_y: str
    hoja_x: Optional[str] = None
    hoja_y: Optional[str] = None


class HojaRutaReq(BaseModel):
    ruta: str


@app.post("/hojas_ruta")
def hojas_ruta(req: HojaRutaReq):
    try:
        return {"hojas": ml.hojas_excel_ruta(req.ruta)}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"No se pudo leer '{req.ruta}': {e}")


@app.post("/tif_info")
def tif_info(req: HojaRutaReq):
    """Metadatos y miniatura de un GeoTIFF, para la vista previa antes de predecir."""
    import base64
    from rasterio.enums import Resampling
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ruta = Path(req.ruta).expanduser()
    if not ruta.is_file():
        raise HTTPException(400, f"No existe el archivo: {ruta}")
    try:
        import rasterio
        with rasterio.open(ruta) as src:
            nombres = ml._nombres_bandas_tif(src)
            # miniatura de la primera banda (o RGB si hay al menos 3), reduciendo por decimación
            factor = max(1, max(src.height, src.width) // 400)
            alto = max(1, src.height // factor)
            ancho = max(1, src.width // factor)
            canales = min(3, src.count)
            arr = src.read(list(range(1, canales + 1)), out_shape=(canales, alto, ancho),
                           resampling=Resampling.average).astype("float64")
            validos = np.isfinite(arr).all(axis=0)
            vmin, vmax = np.nanpercentile(arr, [2, 98])
            fig, ax = plt.subplots(figsize=(4, 4))
            # Fuera de la cuenca no hay datos: queda en blanco sobre fondo blanco.
            ax.set_facecolor("white")
            if canales == 3:
                rgb = np.moveaxis(arr, 0, -1)
                rgb = np.clip((rgb - vmin) / max(vmax - vmin, 1e-9), 0, 1)
                # Fuera de la cuenca (sin datos) se pinta blanco.
                rgb = np.nan_to_num(rgb, nan=1.0)
                rgb[~validos] = 1.0
                ax.imshow(np.clip(rgb, 0, 1))
                titulo = "RGB (primeras 3 bandas)"
            else:
                cmap = plt.get_cmap("viridis").copy()
                cmap.set_bad("white")
                ax.imshow(np.ma.array(arr[0], mask=~validos), cmap=cmap,
                          vmin=vmin, vmax=vmax)
                titulo = f"{nombres[0]}"
            ax.set_title(titulo, fontsize=9)
            ax.axis("off")
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
            plt.close(fig)
            png = base64.b64encode(buf.getvalue()).decode("ascii")
            columnas = ml.inspeccionar_columnas(src)
            categorias = {}
            for c in columnas:
                categorias.setdefault(c["categoria"], []).append(c["etiqueta"])
            return limpio({
                "bandas": nombres,
                "columnas": columnas,
                "resumen": {
                    "coordenadas": sorted(categorias.get("coordenada_x", [])
                                          + categorias.get("coordenada_y", [])),
                    "ids": categorias.get("id", []),
                    "altura": categorias.get("altura", []),
                    "bandas": categorias.get("banda", []),
                    "ignoradas": categorias.get("ignorada", []),
                    "otras": categorias.get("otra", []),
                },
                "crs": str(src.crs) if src.crs else None,
                "res": list(src.res),
                "filas": src.height, "columnas_px": src.width,
                "n_bandas": src.count,
                "nodata": src.nodata,
                "bounds": list(src.bounds),
                "preview_png": f"data:image/png;base64,{png}",
            })
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"No se pudo leer el GeoTIFF: {e}")


@app.post("/datasets/desde_rutas")
def crear_dataset_desde_rutas(req: RutasReq):
    """Crea el dataset leyendo los archivos del disco del servidor.

    Con CSV grandes, enviarlos por el navegador obliga a Streamlit a mantener
    varias copias en memoria y provoca MemoryError. Leer desde disco lo evita.
    """
    rutas = (Path(req.ruta_x).expanduser(), Path(req.ruta_y).expanduser())
    for p in rutas:
        if not p.is_file():
            raise HTTPException(400, f"No existe el archivo: {p}")
    try:
        df_x = ml.leer_archivo_ruta(rutas[0], req.hoja_x)
        df_y = ml.leer_archivo_ruta(rutas[1], req.hoja_y)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"No se pudo leer el archivo: {e}")
    return _armar_dataset(df_x, df_y)


@app.post("/datasets/{did}/preparar")
def preparar(did: str, cfg: PrepConfig):
    X, y, info = _datos(did, cfg)
    resp = dict(info)
    resp.update(
        n_filas=len(X), n_vars=int(X.shape[1]), features=list(X.columns),
        pct_faltantes=float(100 * X.isna().to_numpy().mean()),
        diagnostico=a_json(ml.diagnostico_columnas(X, cfg.umbral_card)),
        sugerido_clf=ml.es_clasificacion(y),
        n_clases=int(y.nunique()),
        distribucion=None, desbalanceado=False, prop_mayor=None, clase_min=None,
        hist=None, describe=None,
    )
    if y.nunique() <= 50:
        dist = y.value_counts()
        prop = dist.max() / len(y)
        resp["distribucion"] = {str(k): int(v) for k, v in dist.items()}
        resp["prop_mayor"] = float(prop)
        resp["desbalanceado"] = bool(prop > 0.7 or dist.max() / max(dist.min(), 1) > 5)
        resp["clase_min"] = {"clase": str(dist.idxmin()), "n": int(dist.min())}
    if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y):
        c, e = np.histogram(y.dropna(), bins=30)
        resp["hist"] = {"counts": c.tolist(), "edges": e.tolist()}
        resp["describe"] = a_json(y.describe().to_frame().T)
    return limpio(resp)


@app.post("/datasets/{did}/fuga")
def fuga(did: str, cfg: FugaReq):
    X, y, _ = _datos(did, cfg)
    df, metrica = ml.escanear_fuga(X, y, cfg.es_clf, cfg.random_state)
    return limpio({"tabla": a_json(df), "metrica": metrica})


@app.post("/datasets/{did}/entrenar")
def entrenar(did: str, cfg: TrainConfig):
    X, y, _ = _datos(did, cfg)
    if not cfg.es_clf and not pd.api.types.is_numeric_dtype(y):
        raise HTTPException(400, "Para regresión el target debe ser numérico.")
    try:
        res = ml.entrenar_y_evaluar(X, y, cfg.es_clf, cfg.model_dump())
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Error durante el entrenamiento: {e}")
    mid = uuid.uuid4().hex
    MODELOS[mid] = {"pipeline": res["pipe"], "features": res["features"],
                    "target": cfg.col_objetivo, "es_clf": cfg.es_clf}
    out = ml.empaquetar(res)
    out.update(modelo_id=mid, target=cfg.col_objetivo)
    return limpio(out)


@app.get("/modelos/{mid}/descargar")
def descargar(mid: str):
    m = MODELOS.get(mid)
    if m is None:
        raise HTTPException(404, "Modelo no encontrado.")
    buf = io.BytesIO()
    joblib.dump({"pipeline": m["pipeline"], "features": m["features"], "target": m["target"]}, buf)
    return Response(buf.getvalue(), media_type="application/octet-stream")


@app.post("/modelos/{mid}/predecir")
def predecir(mid: str, archivo: UploadFile = File(...)):
    m = MODELOS.get(mid)
    if m is None:
        raise HTTPException(404, "Modelo no encontrado.")
    try:
        df = ml.leer_archivo(archivo.file.read(), archivo.filename)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"No se pudo leer el archivo: {e}")
    df, _ = indices.agregar_indices_espectrales(df)
    faltan = [c for c in m["features"] if c not in df.columns]
    if faltan:
        raise HTTPException(400, f"Faltan columnas en el archivo nuevo: {faltan}")
    try:
        preds = m["pipeline"].predict(ml.preparar_X(df[m["features"]]))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"No se pudo predecir: {e}")
    col_pred = f"prediccion_{m['target']}"
    col_x = _detectar_coord(df.columns, COLS_X)
    col_y = _detectar_coord(df.columns, COLS_Y)
    coords = [c for c in (col_x, col_y) if c is not None]
    salida = df[coords].copy() if coords else pd.DataFrame(index=df.index)
    salida[col_pred] = preds
    return limpio({"preview": a_json(salida.head(50)), "csv": salida.to_csv(index=False),
                   "n_filas": len(salida)})


@app.post("/modelos/{mid}/predecir_varios")
def predecir_varios(mid: str, archivos: list[UploadFile] = File(...)):
    """Predice sobre varios CSV/Excel/GeoTIFF, concatenándolos por coordenadas."""
    m = MODELOS.get(mid)
    if m is None:
        raise HTTPException(404, "Modelo no encontrado.")
    df, malla = _leer_fuentes(_fuentes_upload(archivos), m["features"])
    return _predecir_df(m, df, malla)


@app.post("/modelos/{mid}/predecir_carpeta")
def predecir_carpeta(mid: str, req: CarpetaReq):
    """Predice leyendo todos los CSV/Excel/GeoTIFF de una carpeta local del servidor.

    Evita subir los archivos por el navegador (Streamlit copia en memoria todo lo
    que recibe y con muchas hojas/CSV grandes provoca MemoryError).

    Si la carpeta contiene un único GeoTIFF, se procesa por bloques: un ráster de
    16 millones de píxeles no cabe en memoria como DataFrame completo.
    """
    m = MODELOS.get(mid)
    if m is None:
        raise HTTPException(404, "Modelo no encontrado.")
    fuentes = _fuentes_carpeta(req.ruta)
    if len(fuentes) == 1 and str(fuentes[0][0]).lower().endswith((".tif", ".tiff")):
        carpeta = Path(req.ruta).expanduser()
        return limpio(_predecir_tif(m, carpeta / fuentes[0][0]))
    df, malla = _leer_fuentes(fuentes, m["features"])
    return _predecir_df(m, df, malla)


@app.get("/predicciones/{nombre}")
def descargar_prediccion(nombre: str):
    """Descarga el CSV de una predicción grande, servido desde disco."""
    ruta = Path(tempfile.gettempdir()) / nombre
    if not ruta.is_file() or not nombre.endswith(".csv"):
        raise HTTPException(404, "Predicción no encontrada.")
    return Response(ruta.read_bytes(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{nombre}"'})
