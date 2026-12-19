"""Gráficos del README a partir de los datos y predicciones del análisis."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


AZUL = "#334f68"
VERDE = "#087e74"
NARANJA = "#bd641e"
GRIS = "#9aaebb"
TEXTO = "#152b3c"
SECUNDARIO = "#526579"
COLORES_MODELOS = [AZUL, VERDE, NARANJA]


def _numero(valor, decimales=0):
    return f"{valor:,.{decimales}f}".translate(str.maketrans(",.", ".,"))


def _porcentaje(valor, decimales=2):
    return f"{_numero(100 * valor, decimales)} %"


def _cabecera(fig, titulo, subtitulo):
    fig.suptitle(titulo, x=0.06, y=0.98, ha="left", fontsize=18, fontweight="bold")
    fig.text(0.06, 0.91, subtitulo, color=SECUNDARIO, fontsize=11)


def _eje_porcentaje(ax):
    ax.set_ylim(0, 110)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))


def _metricas(y, probabilidades, umbral):
    predicciones = np.asarray(probabilidades) >= umbral
    tn, fp, fn, tp = confusion_matrix(y, predicciones, labels=[0, 1]).ravel()
    return tp / (tp + fn), tn / (tn + fp)


def _guardar(fig, carpeta, nombre):
    ruta = carpeta / nombre
    fig.savefig(ruta, dpi=160, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)
    return ruta


def _distribucion(datos, carpeta):
    conteos = datos["Loan Status"].value_counts().reindex([0, 1], fill_value=0)
    grupos = datos.groupby("Previous Loan")["Loan Status"].agg(["size", "mean"])
    grupos = grupos.reindex(["No", "Yes"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.77, bottom=0.22, wspace=0.28)
    _cabecera(fig, "Qué muestran las solicitudes originales",
              f"Dataset original · {_numero(len(datos))} solicitudes · 0 = rechazo, 1 = aprobación")

    ax = axes[0]
    barras = ax.bar([0, 1], conteos, color=[AZUL, VERDE], width=0.6)
    ax.set_title("Distribución de la decisión histórica", loc="left", pad=18, fontsize=12)
    ax.set_xticks([0, 1], ["Rechazo", "Aprobación"])
    ax.set_ylabel("Solicitudes")
    ax.set_ylim(0, conteos.max() * 1.24)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda valor, _: _numero(valor)))
    for barra, cantidad in zip(barras, conteos):
        ax.text(barra.get_x() + barra.get_width() / 2, cantidad + conteos.max() * 0.025,
                f"{_numero(cantidad)}\n{_porcentaje(cantidad / len(datos), 1)}",
                ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax = axes[1]
    aprobaciones = grupos["mean"].to_numpy()
    rechazos = 1 - aprobaciones
    ax.bar([0, 1], rechazos, color=AZUL, width=0.6)
    ax.bar([0, 1], aprobaciones, bottom=rechazos, color=VERDE, width=0.6)
    ax.set_title("Decisiones según Previous Loan", loc="left", pad=18, fontsize=12)
    ax.set_xticks([0, 1], [f"{grupo}\nn = {_numero(grupos.loc[grupo, 'size'])}"
                           for grupo in grupos.index])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for i, (rechazo, aprobacion) in enumerate(zip(rechazos, aprobaciones)):
        ax.text(i, rechazo / 2, _porcentaje(rechazo, 1), ha="center", va="center",
                color="white", fontsize=12, fontweight="bold")
        if aprobacion:
            ax.text(i, rechazo + aprobacion / 2, _porcentaje(aprobacion, 1),
                    ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        else:
            ax.text(i, 1.03, "0 % de aprobaciones", ha="center", color=VERDE, fontsize=11)
    fig.legend(handles=[Patch(color=AZUL, label="Rechazo"), Patch(color=VERDE, label="Aprobación")],
               loc="lower center", bbox_to_anchor=(0.76, 0.03), ncol=2, frameon=False)
    return _guardar(fig, carpeta, "distribucion_datos.png")


def _comparacion(y_val, probabilidades, umbrales, carpeta):
    nombres = list(probabilidades)
    antes = np.array([_metricas(y_val, probabilidades[nombre], 0.5) for nombre in nombres])
    despues = np.array([_metricas(y_val, probabilidades[nombre], umbrales[nombre])
                        for nombre in nombres])
    etiquetas = {
        "Regresión logística": "Regresión\nlogística",
        "Árbol de decisión": "Árbol de\ndecisión",
        "XGBoost": "XGBoost",
    }
    posiciones = np.arange(len(nombres))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.1))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.77, bottom=0.28, wspace=0.2)
    _cabecera(fig, "El efecto de ajustar el umbral",
              f"Validación · {_numero(len(y_val))} solicitudes · umbrales seleccionados con recall > 80 %")
    for i, (ax, titulo) in enumerate(zip(axes, ["Recall de aprobaciones", "Especificidad de rechazos"])):
        ax.set_title(titulo, loc="left", pad=16, fontsize=12)
        for desplazamiento, valores, color in [(-0.19, antes[:, i], GRIS), (0.19, despues[:, i], VERDE)]:
            barras = ax.bar(posiciones + desplazamiento, valores * 100, width=0.34, color=color)
            ax.bar_label(barras, labels=[_porcentaje(valor, 1) for valor in valores], padding=4, fontsize=10.5)
        ax.set_xticks(posiciones, [f"{etiquetas[nombre]}\nτ = {_numero(umbrales[nombre], 4)}"
                                   for nombre in nombres], fontsize=10.5)
        _eje_porcentaje(ax)
    axes[0].axhline(80, color=NARANJA, linestyle="--", linewidth=1.2)
    fig.legend(handles=[Patch(color=GRIS, label="Umbral 0,5"),
                        Patch(color=VERDE, label="Umbral seleccionado"),
                        Line2D([0], [0], color=NARANJA, linestyle="--", label="Referencia de recall: 80 %")],
               loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=3, frameon=False, fontsize=11)
    return _guardar(fig, carpeta, "comparacion_umbrales.png")


def _curvas_roc(y_val, probabilidades, umbrales, carpeta):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.81, bottom=0.16)
    _cabecera(fig, "Curvas ROC de los tres modelos",
              f"Validación · {_numero(len(y_val))} solicitudes · los marcadores indican el umbral elegido")
    for (nombre, proba), color, estilo, marcador in zip(
            probabilidades.items(), COLORES_MODELOS, ["--", "-", "-."], ["o", "s", "D"]):
        fpr, tpr, _ = roc_curve(y_val, proba)
        auc = roc_auc_score(y_val, proba)
        etiqueta = f"{nombre} · AUC {_numero(auc, 4)} · τ {_numero(umbrales[nombre], 4)}"
        ax.plot(fpr, tpr, label=etiqueta, color=color, linestyle=estilo, linewidth=2)
        recall, especificidad = _metricas(y_val, proba, umbrales[nombre])
        ax.scatter(1 - especificidad, recall, color=color, marker=marcador, s=85,
                   edgecolor="white", linewidth=1.2, zorder=4)
    ax.plot([0, 1], [0, 1], color=GRIS, linestyle=":", linewidth=1.3, label="Referencia aleatoria")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Falsos positivos (1 − especificidad)",
           ylabel="Recall de aprobaciones")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#dbe4ec", fontsize=10.5)
    return _guardar(fig, carpeta, "curvas_roc_validacion.png")


def _matriz_prueba(y_test, probabilidades, umbral, carpeta):
    matriz = confusion_matrix(y_test, np.asarray(probabilidades) >= umbral, labels=[0, 1])
    proporciones = matriz / matriz.sum(axis=1, keepdims=True)
    recall, especificidad = _metricas(y_test, probabilidades, umbral)
    colores = np.array([[to_rgb("#e0f3ee"), to_rgb("#fff0e4")],
                        [to_rgb("#fff0e4"), to_rgb("#e0f3ee")]])
    etiquetas = [["Rechazo correcto", "Falsa aprobación"], ["Falso rechazo", "Aprobación correcta"]]

    fig, (ax, resumen) = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [2.1, 1]})
    fig.subplots_adjust(left=0.08, right=0.97, top=0.8, bottom=0.16, wspace=0.18)
    _cabecera(fig, "Cómo se comporta el árbol en la prueba final",
              f"Prueba · {_numero(len(y_test))} solicitudes · umbral fijo {_numero(umbral, 4)}")
    ax.imshow(colores)
    ax.grid(False)
    for fila in range(2):
        for columna in range(2):
            color = VERDE if fila == columna else NARANJA
            ax.text(columna, fila - 0.18, _numero(matriz[fila, columna]), ha="center", va="center",
                    fontsize=25, fontweight="bold", color=color)
            ax.text(columna, fila + 0.06, etiquetas[fila][columna], ha="center", va="center", fontsize=11)
            ax.text(columna, fila + 0.25, f"{_porcentaje(proporciones[fila, columna])} de esta clase",
                    ha="center", va="center", fontsize=10.5, color=SECUNDARIO)
    ax.set_xticks([0, 1], ["Rechazo (0)", "Aprobación (1)"])
    ax.set_yticks([0, 1], ["Rechazo (0)", "Aprobación (1)"])
    ax.set(xlabel="Predicción del modelo", ylabel="Decisión registrada")
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for borde in ax.spines.values():
        borde.set_visible(False)

    resumen.axis("off")
    for y, etiqueta, valor in [(0.9, "ROC AUC en prueba", _numero(roc_auc_score(y_test, probabilidades), 5)),
                               (0.59, "Recall de aprobaciones", _porcentaje(recall)),
                               (0.28, "Especificidad de rechazos", _porcentaje(especificidad))]:
        resumen.text(0, y, etiqueta, fontsize=11.5, color=SECUNDARIO)
        resumen.text(0, y - 0.13, valor, fontsize=26, color=VERDE, fontweight="bold")
    return _guardar(fig, carpeta, "matriz_confusion_prueba.png")


def _importancia(importancia, n_validacion, carpeta):
    datos = importancia.sort_values("importancia_media", ascending=False).head(8)
    nombres = {
        "Previous Loan": "Previous Loan", "Loan interest Rate": "Tasa de interés",
        "Person Income": "Ingresos", "Loan percentage": "Préstamo / ingreso",
        "Home Onwership": "Situación de vivienda", "Loan Intent": "Finalidad del préstamo",
        "Credit Score": "Puntaje crediticio", "Loan Amount": "Monto solicitado",
    }
    etiquetas = [nombres.get(nombre, nombre) for nombre in datos["variable"]]
    medias = datos["importancia_media"].to_numpy()
    desvios = datos["desv"].to_numpy()
    posiciones = np.arange(len(datos))

    fig, ax = plt.subplots(figsize=(12, 6.1))
    fig.subplots_adjust(left=0.25, right=0.97, top=0.8, bottom=0.16)
    _cabecera(fig, "De qué variables depende el árbol elegido",
              f"Validación · {_numero(n_validacion)} solicitudes · 8 variables principales · 10 permutaciones")
    ax.barh(posiciones, medias, xerr=desvios, height=0.6, color=[VERDE] + [AZUL] * (len(datos) - 1),
            error_kw={"ecolor": TEXTO, "capsize": 3, "elinewidth": 1})
    margen = max(medias.max(), 0.01) * 0.025
    for y, media, desvio in zip(posiciones, medias, desvios):
        ax.text(media + desvio + margen, y, _numero(media, 3), va="center", fontsize=11)
    ax.set_yticks(posiciones, etiquetas)
    ax.invert_yaxis()
    ax.set_xlim(0, (medias + desvios).max() * 1.2)
    ax.set_xlabel("Disminución media del ROC AUC al permutar la variable")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda valor, _: _numero(valor, 2)))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    fig.text(0.25, 0.025, "Barras de error: ±1 desviación estándar entre las diez repeticiones.",
             fontsize=10.5, color=SECUNDARIO)
    return _guardar(fig, carpeta, "importancia_arbol.png")


def _sensibilidad(y_val, probabilidades_con, umbral_con, probabilidades_sin, carpeta):
    fpr, tpr, umbrales = roc_curve(y_val, probabilidades_sin, drop_intermediate=False)
    candidatos = np.flatnonzero(tpr > 0.8)
    elegido = max(candidatos, key=lambda i: (1 - fpr[i], tpr[i]))
    umbral_sin = float(umbrales[elegido])
    con = _metricas(y_val, probabilidades_con, umbral_con)
    sin = _metricas(y_val, probabilidades_sin, umbral_sin)

    fig, ax = plt.subplots(figsize=(12, 5.8))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.77, bottom=0.25)
    _cabecera(fig, "Qué cambia al quitar Previous Loan",
              f"Árbol reentrenado con y sin la variable · mismas {_numero(len(y_val))} solicitudes de validación")
    posiciones = np.arange(2)
    for desplazamiento, valores, color in [(-0.19, con, VERDE), (0.19, sin, NARANJA)]:
        barras = ax.bar(posiciones + desplazamiento, np.array(valores) * 100, width=0.34, color=color)
        ax.bar_label(barras, labels=[_porcentaje(valor) for valor in valores], padding=5, fontsize=12)
    ax.set_xticks(posiciones, ["Recall de aprobaciones", "Especificidad de rechazos"])
    _eje_porcentaje(ax)
    fig.legend(handles=[Patch(color=VERDE, label=f"Con Previous Loan · umbral {_numero(umbral_con, 4)}"),
                        Patch(color=NARANJA, label=f"Sin Previous Loan · umbral {_numero(umbral_sin, 4)}")],
               loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=2, frameon=False, fontsize=11)
    return _guardar(fig, carpeta, "sensibilidad_previous_loan.png")


def generar_graficos_readme(*, datos_originales, y_val, probabilidades_validacion, umbrales,
                           y_test, probabilidades_test, umbral_test, importancia,
                           probabilidades_sin_previous_loan, carpeta="assets/graficos"):
    """Exporta seis PNG usando predicciones ya calculadas, sin reentrenar modelos."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    estilo = {
        "font.family": "DejaVu Sans", "font.size": 12, "text.color": TEXTO,
        "axes.labelcolor": TEXTO, "axes.titlecolor": TEXTO, "axes.edgecolor": "#cbd5e1",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7, "xtick.color": SECUNDARIO, "ytick.color": SECUNDARIO,
        "xtick.major.size": 0, "ytick.major.size": 0,
    }
    with plt.rc_context(estilo):
        return [
            _distribucion(datos_originales, carpeta),
            _comparacion(y_val, probabilidades_validacion, umbrales, carpeta),
            _curvas_roc(y_val, probabilidades_validacion, umbrales, carpeta),
            _matriz_prueba(y_test, probabilidades_test, umbral_test, carpeta),
            _importancia(importancia, len(y_val), carpeta),
            _sensibilidad(y_val, probabilidades_validacion["Árbol de decisión"],
                          umbrales["Árbol de decisión"], probabilidades_sin_previous_loan, carpeta),
        ]
