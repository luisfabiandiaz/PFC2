"""
Matriz teselada de AST-CC para las diapositivas (lámina R3)
===========================================================
Versión de la figura de AST-CC/07_visualizacion.py pensada para proyectar: árbol
resumido de días laborables, sin título interno ni números de soporte, con letra
grande y ejes simplificados. Reutiliza la geometría de 07_visualizacion.py.

Salida: Latex/figs/teselada_weekday_diapositiva.png
Ejecutar con el entorno stcc (ver Implementaciones/README.md).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
IMPL = AQUI.parents[1] / "Implementaciones"
spec = importlib.util.spec_from_file_location("vis", IMPL / "AST-CC/07_visualizacion.py")
vis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vis)

plt = vis.plt
SALIDA = AQUI.parent / "figs/teselada_weekday_diapositiva.png"
PERIODO = "weekday"


def main():
    X = np.load(vis.DATOS / f"Calibracion/conteos_diarios_{PERIODO}.npy")
    O, D = X.sum(0), X.shape[0]
    rho, tau = vis.cargar_base(PERIODO)
    res = vis.ASTCC(vis.Parametros(delta=vis.DELTA[PERIODO]),
                    np.random.default_rng(vis.SEMILLA)).ajustar(X, rho, tau)
    print(f"{len(res.hojas())} hojas, {len(res.internos())} cortes")

    orden_g, orden_h, ancho, alto, x_de, y_de = vis.disposicion_global(O, rho, tau)
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(3.9, 3.4))
    norma, cmap = vis.Normalize(0, float(O.max() / D)), plt.get_cmap("YlOrRd")
    for raiz in res.raices:
        g, h = rho[raiz.filas[0]], tau[raiz.cols[0]]
        for hoja, x, y, w, alt in vis.disponer(raiz, x_de[h], y_de[g]):
            filas = hoja.filas[np.argsort(O.sum(1)[hoja.filas])]
            cols = hoja.cols[np.argsort(O.sum(0)[hoja.cols])]
            ax.imshow(O[np.ix_(filas, cols)] / D, extent=(x, x + w, y, y + alt), origin="lower",
                      cmap=cmap, norm=norma, aspect="auto", interpolation="nearest")
            if hoja.profundidad > 0:
                ax.add_patch(vis.Rectangle((x, y), w, alt, fill=False, edgecolor="#1f5fd1", linewidth=1.3))
        ax.add_patch(vis.Rectangle((x_de[h], y_de[g]), ancho[h], alto[g], fill=False,
                                   edgecolor="black", linewidth=1.4))
    ax.set_xlim(0, len(tau))
    ax.set_ylim(0, len(rho))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("franjas horarias (agrupadas)")
    ax.set_ylabel("zonas de Manhattan (agrupadas)")
    barra = fig.colorbar(plt.cm.ScalarMappable(norma, cmap), ax=ax, fraction=0.05, pad=0.03)
    barra.set_label("viajes por día")
    fig.tight_layout()
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SALIDA, dpi=300)
    plt.close(fig)
    print(f"Figura en {SALIDA}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
