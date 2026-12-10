from pathlib import Path

import pandas as pd


class DataLoader:
    """Carga y valida el dataset en formato DataFrame."""

    def __init__(self, ruta):
        self.ruta = Path(ruta)

    def cargar_datos(self) -> pd.DataFrame:

        datos = pd.read_csv(self.ruta)

        return datos
