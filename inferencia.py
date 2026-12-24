"""Carga los tres modelos entrenados y calcula predicciones. No requiere TensorFlow."""
import json
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

RUTA = Path(__file__).parent / "modelos"


class Modelos:
    def __init__(self, ruta=RUTA):
        self.meta = json.loads((ruta / "meta.json").read_text(encoding="utf-8"))
        self.rl = joblib.load(ruta / "regresion_logistica.joblib")
        self.gbm = lgb.Booster(model_str=(ruta / "lightgbm.txt").read_text(encoding="utf-8"))
        self.red = dict(np.load(ruta / "red_neuronal.npz"))
        self.num, self.cat = self.meta["numericas"], self.meta["categoricas"]

    def _suavizar(self, x):
        x = x.copy()
        x[self.meta["sesgadas"]] = np.log1p(x[self.meta["sesgadas"]])
        x[self.meta["centradas"]] = x[self.meta["centradas"]].clip(-60, 60)
        return x

    def _codigos(self, x, c):
        return pd.Categorical(x[c], categories=self.meta["niveles"][c]).codes

    def _tabla_gbm(self, x):
        x = x[self.num + self.cat].copy()
        for c in self.cat:
            x[c] = self._codigos(x, c)
        return x.astype(float)

    def _red(self, s):
        r = self.red
        n = s[self.num].to_numpy(float)
        n = (np.where(np.isnan(n), r["imp"], n) - r["media"]) / r["escala"]
        h = np.concatenate([n] + [r[f"emb_{c}"][self._codigos(s, c) + 1] for c in self.cat], axis=1)
        for capa in self.meta["capas"][:-1]:
            h = np.maximum(h @ r[f"{capa}_W"] + r[f"{capa}_b"], 0)
        return 1 / (1 + np.exp(-(h @ r["salida_W"] + r["salida_b"]))).ravel()

    def predecir(self, x):
        s = self._suavizar(x)
        return {"Regresión logística": self.rl.predict_proba(s)[:, 1],
                "LightGBM": self.gbm.predict(self._tabla_gbm(x)),
                "Red neuronal": self._red(s)}

    def explicar(self, x):
        """Aporte de cada variable a la predicción de LightGBM (valores SHAP, en log-odds)."""
        v = self.gbm.predict(self._tabla_gbm(x), pred_contrib=True)[0][:-1]
        return pd.Series(v, index=self.num + self.cat)
