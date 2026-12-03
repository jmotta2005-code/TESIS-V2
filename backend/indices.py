"""Índices espectrales derivados a partir de bandas.

Las bandas se detectan por nombre (B2, ..., B8A, B11, B12) sin distinguir
mayúsculas/minúsculas. Solo se calcula un índice si el DataFrame contiene todas
las bandas que necesita.
"""
import numpy as np
import pandas as pd

# Bandas que procesa el sistema. Se excluyen las atmosféricas de 60 m:
# B1 (aerosoles), B9 (vapor de agua) y B10 (cirrus). No intervienen en ningún
# índice de salinidad y llegan a otra escala, así que no deben entrar al modelo.
BANDAS = {"B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"}

BANDAS_IGNORADAS = {"B1", "B9", "B10"}


def _dividir(a, b):
    """División que devuelve NaN cuando el denominador es 0."""
    a = pd.Series(a, dtype="float64")
    b = pd.Series(b, dtype="float64")
    return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _raiz(s):
    """Raíz cuadrada que devuelve NaN para valores negativos."""
    s = pd.Series(s, dtype="float64")
    return s.where(s >= 0).pow(0.5)


FORMULAS = {
    "EQSI 1": (("B2", "B4"), lambda b: _dividir(b["B2"], b["B4"])),
    "SI 2": (("B3", "B4"), lambda b: _dividir(b["B3"] - b["B4"], b["B3"] + b["B4"])),
    "SI 3": (("B3", "B4", "B2"), lambda b: _dividir(b["B3"] * b["B4"], b["B2"])),
    "SI 4": (("B11", "B8A"), lambda b: _dividir(b["B11"], b["B8A"])),
    "SI 5": (("B2", "B4", "B3"), lambda b: _dividir(b["B2"] * b["B4"], b["B3"])),
    "SI 6": (("B4", "B8A", "B3"), lambda b: _dividir(b["B4"] * b["B8A"], b["B3"])),
    "SI 7": (("B4", "B3"), lambda b: _raiz(b["B4"] ** 2 * b["B3"] ** 2)),
    "SI 8": (("B3", "B4"), lambda b: _raiz(b["B3"] * b["B4"])),
    "SI 9": (("B3", "B4", "B8A"), lambda b: _raiz(b["B3"] ** 2 * b["B4"] ** 2 * b["B8A"] ** 2)),
    "SI 10": (("B2", "B4"), lambda b: _raiz(b["B2"] * b["B4"])),
    "SI 11": (("B11", "B12"), lambda b: _dividir(b["B11"], b["B12"])),
    "SI 12": (("B3", "B4", "B8A"), lambda b: 2 * b["B3"] - (b["B4"] + b["B8A"])),
    "SI 13": (("B3", "B4"), lambda b: (b["B3"] + b["B4"]) / 2),
    "SI 14": (("B3", "B4", "B8A"), lambda b: (b["B3"] + b["B4"] + b["B8A"]) / 2),
    "SI 15": (("B3", "B4", "B8A"), lambda b: _raiz(b["B3"] ** 2 + b["B4"] ** 2 + b["B8A"] ** 2)),
    "SBI": (("B3", "B8A"), lambda b: _raiz(b["B3"] ** 2 + b["B8A"] ** 2)),
    "NDSI 1": (("B4", "B8A"), lambda b: _dividir(b["B4"] - b["B8A"], b["B4"] + b["B8A"])),
    "Aster - SI": (("B11", "B12"), lambda b: _dividir(b["B11"] - b["B12"], b["B11"] + b["B12"])),
    "SSSI 1": (("B4", "B8A"), lambda b: b["B4"] - b["B8A"]),
    "SSSI 2": (("B4", "B8A"), lambda b: _dividir(b["B4"] * b["B8A"] - b["B8A"] ** 2, b["B4"])),
    "BI": (("B4", "B8A"), lambda b: _raiz(b["B4"] ** 2 * b["B8A"] ** 2)),
    "CRSI": (("B8", "B4", "B3", "B2"), lambda b: _raiz(
        _dividir(b["B8"] * b["B4"] - b["B3"] * b["B2"],
                 b["B8"] * b["B4"] + b["B3"] * b["B2"]))),
    "VSSI": (("B3", "B4", "B8A"), lambda b: 2 * b["B3"] - 5 * (b["B4"] + b["B8A"])),
    "ERSSI": (("B3", "B2", "B11"), lambda b: _dividir(b["B3"] ** 2, b["B2"] * b["B11"])),
}


def bandas_ignoradas_presentes(df) -> list:
    """Columnas del archivo que son bandas atmosféricas (B1, B9, B10).

    El sistema no las usa; se devuelven para poder avisar de que se descartan en
    lugar de eliminarlas en silencio.
    """
    encontradas = []
    for col in df.columns:
        clave = str(col).strip().upper().replace(" ", "")
        if clave in BANDAS_IGNORADAS:
            encontradas.append(str(col))
    return encontradas


def _detectar_bandas(df: pd.DataFrame) -> dict:
    """Devuelve {banda_normalizada: columna_original}."""
    mapa = {}
    for col in df.columns:
        clave = str(col).strip().upper().replace(" ", "")
        if clave in BANDAS and clave not in mapa:
            mapa[clave] = col
    return mapa


def agregar_indices_espectrales(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Añade al DataFrame las columnas de índices espectrales calculables.

    Devuelve (dataframe_con_indices, nombres_de_columnas_agregadas).
    Modifica una copia, pero sin duplicar las bandas: las series se toman del
    propio DataFrame y solo se convierten a float64 las que no lo son. Con un
    ráster grande, el pico de memoria importa.
    """
    bandas = _detectar_bandas(df)
    if not bandas:
        return df, []

    class _Bandas:
        """Vista de las bandas como float64, convirtiendo solo si hace falta."""

        __slots__ = ("_df", "_mapa", "_cache")

        def __init__(self, df, mapa):
            self._df = df
            self._mapa = mapa
            self._cache = {}

        def __getitem__(self, clave):
            if clave not in self._cache:
                s = self._df[self._mapa[clave]]
                self._cache[clave] = s if s.dtype == "float64" else s.astype("float64")
            return self._cache[clave]

    valores = _Bandas(df, bandas)
    salida = df.copy()
    agregadas = []
    for nombre, (requeridas, formula) in FORMULAS.items():
        # Se reutiliza cada fórmula existente como está: solo se le pasa la vista.
        if nombre in salida.columns:
            continue
        if not all(b in bandas for b in requeridas):
            continue
        salida[nombre] = _formula_float32(formula, valores)
        agregadas.append(nombre)
    return salida, agregadas


def _formula_float32(formula, valores):
    """Calcula una fórmula y la devuelve en float32 (la mitad de memoria)."""
    res = formula(valores)
    return res.to_numpy(dtype="float32", na_value=np.nan)
