import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.metrics import precision_recall_curve
from inferencia import Modelos

st.set_page_config(page_title="Alerta de clientes insatisfechos", page_icon="📦", layout="wide")
st.markdown("<style>.block-container{padding-top:2.2rem}</style>", unsafe_allow_html=True)
COLOR = {"Regresión logística": "#2a78d6", "LightGBM": "#eb6834", "Red neuronal": "#1baf7a"}
ESCALA = alt.Scale(domain=list(COLOR), range=list(COLOR.values()))
PAGO = {"credit_card": "Tarjeta de crédito", "boleto": "Boleto bancario", "voucher": "Bono", "debit_card": "Tarjeta débito"}
CATS = {"bed_bath_table": "Cama, baño y mesa", "health_beauty": "Salud y belleza", "sports_leisure": "Deportes y ocio",
        "furniture_decor": "Muebles y decoración", "computers_accessories": "Accesorios de computador", "housewares": "Artículos del hogar",
        "watches_gifts": "Relojes y regalos", "telephony": "Telefonía", "garden_tools": "Jardín y herramientas", "auto": "Automotriz",
        "toys": "Juguetes", "cool_stuff": "Novedades", "perfumery": "Perfumería", "baby": "Bebés", "electronics": "Electrónica",
        "stationery": "Papelería", "fashion_bags_accessories": "Bolsos y accesorios", "pet_shop": "Mascotas",
        "office_furniture": "Muebles de oficina", "luggage_accessories": "Maletas", "consoles_games": "Consolas y juegos",
        "small_appliances": "Electrodomésticos pequeños", "musical_instruments": "Instrumentos musicales", "sin_categoria": "Sin categoría"}


def co(x, d=1):
    """Número con formato colombiano: 1.234,5"""
    return f"{x + 1e-9:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


@st.cache_resource
def cargar():
    return Modelos()


@st.cache_data
def pedidos():
    return pd.read_csv(Path(__file__).parent / "datos" / "pedidos_prueba.csv.gz")


M, D = cargar(), pedidos()
META, ETIQ = M.meta, M.meta["etiquetas"]

st.title("Alerta temprana de clientes insatisfechos")
st.caption("Estima, el día en que se envía la encuesta, qué clientes calificarían con 1 o 2 estrellas. Datos reales de Olist (Brasil, 2016-2018).")
t1, t2, t3, t4 = st.tabs(["Simular un pedido", "Lista de contacto", "Comparar modelos", "Sobre el proyecto"])

ESCENARIOS = {
    "Entregado a tiempo": dict(ent=True, prom=24, trans=10, desp=2, tarde=False, nit=1, nven=1),
    "Vencido y sin entregar": dict(ent=False, prom=20, trans=22, desp=9, tarde=True, nit=1, nven=1),
    "Dividido entre dos vendedores": dict(ent=True, prom=24, trans=12, desp=3, tarde=False, nit=2, nven=2)}
BASE = dict(precio=90.0, flete=17.0, cuotas=2, tasa=14, nres=60, dist=430, peso=0.8, vol=7.0, fotos=2, desc=600,
            cat="bed_bath_table", pago="credit_card", ec="SP", ev="SP")


def aplicar():
    st.session_state.update({**BASE, **ESCENARIOS[st.session_state.esc]})


if "precio" not in st.session_state:
    st.session_state.esc = "Vencido y sin entregar"
    aplicar()

with t1:
    izq, der = st.columns([1.15, 1], gap="large")
    with izq:
        st.radio("Punto de partida", list(ESCENARIOS), key="esc", horizontal=True, on_change=aplicar)
        st.subheader("Entrega")
        st.toggle("El cliente ya recibió el pedido", key="ent")
        a, b = st.columns(2)
        a.slider("Días prometidos desde la compra", 3, 60, key="prom")
        b.slider("Días que tardó en llegar" if st.session_state.ent else "Días transcurridos desde la compra", 1, 80, key="trans")
        a.slider("Días hasta el despacho", 0, 30, key="desp")
        b.toggle("El vendedor despachó tarde", key="tarde")
        st.subheader("Pedido")
        a, b, c = st.columns(3)
        a.number_input("Precio total (R$)", 1.0, 14000.0, key="precio", step=10.0)
        b.number_input("Flete (R$)", 0.0, 1800.0, key="flete", step=5.0)
        c.number_input("Cuotas", 1, 24, key="cuotas")
        a.number_input("Artículos", 1, 21, key="nit")
        b.number_input("Vendedores distintos", 1, 5, key="nven")
        c.selectbox("Medio de pago", list(PAGO), key="pago", format_func=PAGO.get)
        niv = META["niveles"]["categoria"]
        st.selectbox("Categoría del producto", sorted(niv, key=lambda k: (k not in CATS, CATS.get(k, k))), key="cat",
                     format_func=lambda k: CATS.get(k, k.replace("_", " ").capitalize()))
        st.subheader("Vendedor")
        a, b = st.columns(2)
        a.slider("Clientes insatisfechos en su historial (%)", 3, 55, key="tasa")
        b.number_input("Reseñas previas", 0, 1800, key="nres")
        with st.expander("Más datos: ubicación y ficha del producto"):
            a, b, c = st.columns(3)
            a.selectbox("Estado del cliente", META["niveles"]["estado_cliente"], key="ec")
            b.selectbox("Estado del vendedor", META["niveles"]["estado_vendedor"], key="ev")
            c.number_input("Distancia (km)", 0, 3600, key="dist")
            a.number_input("Peso (kg)", 0.0, 185.0, key="peso")
            b.number_input("Volumen (litros)", 0.1, 1500.0, key="vol")
            c.number_input("Fotos publicadas", 1, 20, key="fotos")
            a.number_input("Largo de la descripción (caracteres)", 4, 4000, key="desc")
    s = st.session_state
    x = pd.DataFrame([dict(
        precio_total=s.precio, flete_total=s.flete, flete_relativo=s.flete / (s.precio + s.flete), n_items=s.nit,
        n_vendedores=s.nven, n_cuotas=s.cuotas, peso_kg=s.peso, volumen_l=s.vol, n_fotos=s.fotos, largo_descripcion=s.desc,
        distancia_km=s.dist, entregado=float(s.ent), dias_prometidos=s.prom, dias_transcurridos=s.trans,
        dias_vs_promesa=s.trans - s.prom, dias_despacho=min(s.desp, s.trans), despacho_tarde=float(s.tarde),
        tasa_vendedor=s.tasa / 100, n_resenas_vendedor=s.nres, categoria=s.cat, tipo_pago=s.pago, estado_cliente=s.ec, estado_vendedor=s.ev)])
    x[M.num] = x[M.num].astype(float)
    p = {k: float(v[0]) for k, v in M.predecir(x).items()}
    with der:
        st.subheader("Riesgo de insatisfacción")
        r, u = p["LightGBM"], META["umbral"]["LightGBM"]
        st.metric("Modelo recomendado (LightGBM)", f"{co(r*100, 0)} %", f"{co(r/META['tasa_prueba'])} veces el promedio", delta_color="off")
        if r >= u:
            st.error(f"**En riesgo: contactar al cliente.** Supera el umbral de {co(u*100, 0)} %.", icon="🚩")
        else:
            st.success(f"**Sin alerta.** Está por debajo del umbral de {co(u*100, 0)} %.", icon="✅")
        if s.nven > s.nit:
            st.warning("Hay más vendedores que artículos. Revise esos datos.")
        d = pd.DataFrame({"Modelo": list(p), "Riesgo": [v * 100 for v in p.values()]})
        d["t"] = [f"{co(v, 0)} %" for v in d.Riesgo]
        e = alt.Chart(d).encode(y=alt.Y("Modelo:N", sort=list(COLOR), title=None, axis=alt.Axis(labelLimit=200)),
                                x=alt.X("Riesgo:Q", scale=alt.Scale(domain=[0, 100]), title="Riesgo estimado (%)"))
        st.altair_chart((e.mark_bar(size=20, cornerRadiusEnd=4).encode(color=alt.Color("Modelo:N", scale=ESCALA, legend=None), tooltip=["Modelo", "t"])
                         + e.mark_text(align="left", dx=5).encode(text="t")).properties(height=150), width="stretch")
        st.subheader("Qué explica este resultado")
        c = M.explicar(x)
        c = c.reindex(c.abs().sort_values(ascending=False).index)[:7]
        d = pd.DataFrame({"Variable": [ETIQ[i] for i in c.index], "Aporte": c.values, "Efecto": np.where(c > 0, "Sube el riesgo", "Baja el riesgo")})
        st.altair_chart(alt.Chart(d).mark_bar(size=16).encode(
            y=alt.Y("Variable:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)), x=alt.X("Aporte:Q", title="Aporte a la predicción (log-odds)"),
            color=alt.Color("Efecto:N", scale=alt.Scale(domain=["Sube el riesgo", "Baja el riesgo"], range=["#e34948", "#2a78d6"]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["Variable", "Efecto", alt.Tooltip("Aporte:Q", format=".2f")]).properties(height=330), width="stretch")

with t2:
    st.write(f"Los {co(len(D), 0)} pedidos de prueba (julio y agosto de 2018), ordenados por riesgo. Elija cuántos puede contactar el equipo.")
    a, b = st.columns([1, 2])
    mod = a.selectbox("Modelo", ["LightGBM", "Red neuronal", "Regresión logística"])
    q = b.slider("Capacidad: % de pedidos que se contactan", 1, 50, 10)
    o = D.sort_values(f"p_{mod}", ascending=False, kind="stable")
    k = int(round(len(o) * q / 100))
    sel, tot = o.head(k), int(D.insatisfecho_real.sum())
    ac = int(sel.insatisfecho_real.sum())
    c = st.columns(4)
    c[0].metric("Clientes por contactar", co(k, 0))
    c[1].metric("Insatisfechos alcanzados", f"{co(ac, 0)} de {co(tot, 0)}")
    c[2].metric("Cobertura", f"{co(ac/tot*100)} %")
    c[3].metric("Frente a elegir al azar", f"{co(ac/k/META['tasa_prueba'])} veces")
    with st.expander("Estimar el beneficio económico"):
        st.caption("Los tres valores son supuestos suyos. No provienen de los datos.")
        a, b, c = st.columns(3)
        cc = a.number_input("Costo por contacto (R$)", 0.0, 1000.0, 5.0)
        v = b.number_input("Valor de recuperar un cliente (R$)", 0.0, 10000.0, 100.0)
        ex = c.slider("Contactos que logran recuperarlo (%)", 0, 100, 20)
        st.metric("Beneficio neto estimado", f"R$ {co(ac*v*ex/100 - k*cc, 0)}")
    t = sel[["pedido", "fecha_encuesta", f"p_{mod}", "entregado", "dias_vs_promesa", "n_vendedores", "tasa_vendedor", "precio_total", "categoria"]].copy()
    t[f"p_{mod}"] *= 100
    t["tasa_vendedor"] *= 100
    t["entregado"] = t.entregado.astype(bool)
    t["categoria"] = [CATS.get(i, i.replace("_", " ").capitalize()) for i in t.categoria]
    t.columns = ["Pedido", "Fecha de encuesta", "Riesgo", "Entregado", "Días frente a la promesa", "Vendedores", "Historial del vendedor", "Precio (R$)", "Categoría"]
    st.dataframe(t, hide_index=True, width="stretch", height=380, column_config={
        "Riesgo": st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=100),
        "Historial del vendedor": st.column_config.NumberColumn(format="%.0f %%", help="% de clientes insatisfechos en reseñas previas"),
        "Días frente a la promesa": st.column_config.NumberColumn(format="%.0f", help="Positivo: tarde. Negativo: antes de lo prometido"),
        "Vendedores": st.column_config.NumberColumn(format="%.0f"), "Precio (R$)": st.column_config.NumberColumn(format="%.2f")})
    st.download_button("Descargar la lista (CSV)", t.to_csv(index=False).encode("utf-8-sig"), "lista_de_contacto.csv", "text/csv")

with t3:
    R = pd.DataFrame(META["metricas"]).T.loc[list(COLOR)]
    st.write(f"Resultados en {co(len(D), 0)} pedidos posteriores al entrenamiento. Un modelo al azar tendría PR-AUC de {co(META['tasa_prueba'], 3)}.")
    f = R[["PR-AUC", "ROC-AUC", "Precisión", "Recall", "F1", "Brier", "Captura top 10 %"]].map(lambda v: co(v, 3))
    st.dataframe(f.rename_axis("Modelo"), width="stretch")
    st.caption("En Brier, menos es mejor. En las demás, más es mejor.")
    a, b = st.columns(2, gap="large")
    F = []
    for n in COLOR:
        pr, rc, _ = precision_recall_curve(D.insatisfecho_real, D[f"p_{n}"])
        i = np.unique(np.linspace(0, len(pr) - 2, 250).astype(int))
        F.append(pd.DataFrame({"Recall": rc[i], "Precisión": pr[i], "Modelo": n}))
    a.subheader("Precisión y recall")
    a.altair_chart(alt.Chart(pd.concat(F)).mark_line(strokeWidth=2).encode(
        x=alt.X("Recall:Q", title="Recall: insatisfechos detectados"), y=alt.Y("Precisión:Q", title="Precisión: alertas acertadas"),
        color=alt.Color("Modelo:N", scale=ESCALA, legend=alt.Legend(orient="top", title=None)),
        tooltip=["Modelo", alt.Tooltip("Recall:Q", format=".2f"), alt.Tooltip("Precisión:Q", format=".2f")]).properties(height=340), width="stretch")
    b.subheader("Variables más influyentes")
    d = pd.Series(META["importancia"]).head(10)
    d = pd.DataFrame({"Variable": [ETIQ[i] for i in d.index], "Caída": d.values})
    b.altair_chart(alt.Chart(d).mark_bar(size=18, cornerRadiusEnd=4, color=COLOR["LightGBM"]).encode(
        y=alt.Y("Variable:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)), x=alt.X("Caída:Q", title="Caída del ROC-AUC al desordenar la variable (LightGBM)"),
        tooltip=["Variable", alt.Tooltip("Caída:Q", format=".3f")]).properties(height=340), width="stretch")

with t4:
    n = META["n"]
    st.markdown(f"""
**Problema.** Las empresas suelen enterarse de una mala experiencia cuando el cliente ya la publicó. Esta herramienta ordena los pedidos por riesgo para que el equipo de CRM contacte primero a quienes más lo necesitan.

**Datos.** 9 tablas públicas de Olist con 1,55 millones de registros, integradas en {co(n['total'], 0)} pedidos. Entrenamiento: {co(n['entrenamiento'], 0)} pedidos hasta abril de 2018. Validación: {co(n['validacion'], 0)}, mayo y junio. Prueba: {co(n['prueba'], 0)}, julio y agosto.

**Modelos.** Regresión logística, LightGBM y una red neuronal con embeddings. Los tres usan las mismas {len(M.num)} variables numéricas y {len(M.cat)} categóricas.

**Límites.** El modelo solo ve datos del pedido, la entrega y el vendedor. Detecta poco las quejas por el producto en sí. Fue entrenado con datos de Brasil de 2016 a 2018: antes de usarlo en otra empresa hay que reentrenarlo.

Proyecto académico, ACA N.° 1 de Aprendizaje Automático. Especialización en Inteligencia Artificial, CUN.
""")
