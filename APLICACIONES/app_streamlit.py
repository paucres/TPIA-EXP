from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

DIRECTORIO_ARTEFACTOS = Path("artefactos_clase1")

st.set_page_config(
    page_title="GameAnalytics AI - Experto IA",
    page_icon="🎮",
    layout="wide",
)


@st.cache_data
def cargar_catalogo() -> pd.DataFrame:
    # Cacheados en memoria para evitar lecturas de disco cada vez que el usuario interactúa con un widget
    return pd.read_parquet(DIRECTORIO_ARTEFACTOS / "juegos_limpios.parquet")


@st.cache_resource
def cargar_modelos() -> tuple:
    # Los objetos pesados de ML (pipelines, índices) se cargan una sola vez para toda la sesión
    modelo_rating = joblib.load(DIRECTORIO_ARTEFACTOS / "modelo_rating.joblib")
    vectorizador_rec = joblib.load(DIRECTORIO_ARTEFACTOS / "vectorizador_rec.joblib")
    buscador_rec = joblib.load(DIRECTORIO_ARTEFACTOS / "buscador_rec.joblib")
    metricas = joblib.load(DIRECTORIO_ARTEFACTOS / "metricas.joblib")
    return modelo_rating, vectorizador_rec, buscador_rec, metricas


def renderizar_barra_lateral(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filtros Globales")

    anio_min, anio_max = int(df["anio_lanzamiento"].min()), int(df["anio_lanzamiento"].max())
    rango_anios = st.sidebar.slider(
        "Rango de año de lanzamiento",
        min_value=anio_min,
        max_value=anio_max,
        value=(max(anio_min, 2000), anio_max),
    )

    generos_disponibles = ["Todos"] + sorted(df["genero_principal"].unique().tolist())
    genero_seleccionado = st.sidebar.selectbox("Género principal", generos_disponibles)

    nota_minima = st.sidebar.slider("Puntuación mínima (0-5)", 0.0, 5.0, 2.5, step=0.25)

    # Aplicación de filtros sobre el DataFrame
    df_filtrado = df[
        (df["anio_lanzamiento"].between(rango_anios[0], rango_anios[1]))
        & (df["rating"] >= nota_minima)
    ]

    if genero_seleccionado != "Todos":
        df_filtrado = df_filtrado[df_filtrado["genero_principal"] == genero_seleccionado]

    st.sidebar.divider()
    st.sidebar.caption(f"Mostrando **{len(df_filtrado):,}** de **{len(df):,}** videojuegos.")
    return df_filtrado


def pestana_explorador(df_filtrado: pd.DataFrame) -> None:
    st.subheader("Panorámica del Mercado de Videojuegos")

    if df_filtrado.empty:
        st.warning("No hay videojuegos que coincidan con los filtros actuales.")
        return

    # Fila de KPIs principales
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Títulos", f"{len(df_filtrado):,}")
    col2.metric("Nota Media", f"{df_filtrado['rating'].mean():.2f} / 5,0")
    col3.metric("% Multiplataforma", f"{df_filtrado['es_multiplataforma'].mean() * 100:.1f}%")
    col4.metric("Género Top", df_filtrado["genero_principal"].mode()[0])

    st.divider()

    # Gráficos interactivos con Plotly
    col_izq, col_der = st.columns(2)

    with col_izq:
        evolucion_anual = (
            df_filtrado.groupby("anio_lanzamiento", as_index=False)
            .agg(cantidad=("title", "count"), nota_media=("rating", "mean"))
        )
        fig_linea = px.line(
            evolucion_anual,
            x="anio_lanzamiento",
            y="cantidad",
            markers=True,
            title="Evolución de Lanzamientos por Año",
            labels={"anio_lanzamiento": "Año", "cantidad": "Número de Juegos"},
        )
        st.plotly_chart(fig_linea, use_container_width=True)

    with col_der:
        top_generos = df_filtrado["genero_principal"].value_counts().head(10).index
        df_top_generos = df_filtrado[df_filtrado["genero_principal"].isin(top_generos)]
        fig_caja = px.box(
            df_top_generos,
            x="genero_principal",
            y="rating",
            color="genero_principal",
            title="Distribución de Puntuaciones por Género (Top 10)",
            labels={"genero_principal": "Género", "rating": "Puntuación"},
        )
        fig_caja.update_layout(showlegend=False)
        st.plotly_chart(fig_caja, use_container_width=True)

    with st.expander("Ver tabla de datos filtrados"):
        st.dataframe(
            df_filtrado[["title", "anio_lanzamiento", "genero_principal", "plataforma_principal", "rating"]].head(100),
            use_container_width=True,
        )


def pestana_recomendador(df: pd.DataFrame, vectorizador, buscador) -> None:
    st.subheader("Recomendador Híbrido basado en Similitud del Coseno (TF-IDF)")

    modo_busqueda = st.radio(
        "Modo de recomendación:",
        ["Por título existente en el catálogo", "Por descripción libre (búsqueda semántica)"],
        horizontal=True,
    )

    num_recomendaciones = st.slider("Número de recomendaciones", min_value=3, max_value=10, value=5)

    if modo_busqueda == "Por título existente en el catálogo":
        juego_base = st.selectbox("Selecciona un videojuego que te guste:", df["title"].sort_values().unique())
        fila_juego = df[df["title"] == juego_base].iloc[0]

        st.info(f"**Seleccionado:** {fila_juego['title']} ({fila_juego['anio_lanzamiento']}) | Géneros: {fila_juego['genres']} | Nota: {fila_juego['rating']:.1f}")
        texto_consulta = fila_juego["perfil_textual"]
    else:
        texto_consulta = st.text_input(
            "Describe qué tipo de juego buscas (preferiblemente en inglés para coincidir con el dataset):",
            value="dark fantasy open world RPG with challenging combat and deep story",
        )

    if st.button("Buscar Recomendaciones", type="primary") and texto_consulta.strip():
        vector_consulta = vectorizador.transform([texto_consulta])
        distancias, indices = buscador.kneighbors(vector_consulta, n_neighbors=num_recomendaciones + 1)

        resultados = []
        for dist, idx in zip(distancias[0], indices[0]):
            titulo_candidato = df.iloc[idx]["title"]
            # Evitamos recomendar exactamente el mismo juego seleccionado
            if modo_busqueda == "Por título existente en el catálogo" and titulo_candidato == juego_base:
                continue

            similitud_porcentaje = round((1 - dist) * 100, 1)
            resultados.append(
                {
                    "Título": titulo_candidato,
                    "Similitud (%)": similitud_porcentaje,
                    "Año": df.iloc[idx]["anio_lanzamiento"],
                    "Géneros": df.iloc[idx]["genres"],
                    "Plataformas": df.iloc[idx]["platforms"],
                    "Nota": round(df.iloc[idx]["rating"], 2),
                }
            )
            if len(resultados) == num_recomendaciones:
                break

        st.dataframe(pd.DataFrame(resultados), use_container_width=True, hide_index=True)


def pestana_simulador(df: pd.DataFrame, modelo_rating, metricas: dict) -> None:
    st.subheader("Simulador Predictivo de Éxito (LightGBM Regressor)")
    st.caption(
        f"Modelo entrenado sobre {metricas['total_registros']:,} juegos | "
        f"Error Medio Absoluto (MAE) en test: **{metricas['mae']} puntos**."
    )

    with st.form("formulario_simulacion"):
        col1, col2 = st.columns(2)

        with col1:
            titulo_nuevo = st.text_input("Título del proyecto", value="Chronicles of Santander")
            genero_nuevo = st.selectbox("Género principal", sorted(df["genero_principal"].unique()))
            plataforma_nueva = st.selectbox("Plataforma principal", sorted(df["plataforma_principal"].unique()))

        with col2:
            anio_nuevo = st.number_input("Año previsto de lanzamiento", min_value=1990, max_value=2030, value=2026)
            num_plataformas = st.slider("Total de plataformas de lanzamiento", 1, 10, 3)
            num_generos = st.slider("Cantidad de subgéneros", 1, 6, 2)

        sinopsis_nueva = st.text_area(
            "Sinopsis comercial del juego",
            value="An atmospheric action adventure set in northern Spain with tactical combat and exploration.",
        )

        boton_predecir = st.form_submit_button("Predecir Puntuación Esperada", type="primary")

    if boton_predecir:
        perfil_textual = f"{titulo_nuevo} | {genero_nuevo} | {plataforma_nueva} | {sinopsis_nueva}"

        # Construimos un DataFrame con exactamente las mismas columnas que espera el ColumnTransformer
        entrada_modelo = pd.DataFrame(
            [
                {
                    "anio_lanzamiento": anio_nuevo,
                    "antiguedad_anios": 2026 - anio_nuevo,
                    "num_plataformas": num_plataformas,
                    "num_generos": num_generos,
                    "longitud_sinopsis": len(sinopsis_nueva),
                    "genero_principal": genero_nuevo,
                    "plataforma_principal": plataforma_nueva,
                    "perfil_textual": perfil_textual,
                }
            ]
        )

        prediccion = float(modelo_rating.predict(entrada_modelo)[0])
        nota_media_catalogo = float(df["rating"].mean())
        diferencia = prediccion - nota_media_catalogo

        st.success("Inferencia completada:")
        st.metric(
            label=f"Puntuación estimada para '{titulo_nuevo}'",
            value=f"{prediccion:.2f} / 5,0",
            delta=f"{diferencia:+.2f} respecto a la media del catálogo",
        )


def main() -> None:
    st.title("🎮 GameAnalytics AI: De Datos Crudos a Producto Inteligente")

    if not DIRECTORIO_ARTEFACTOS.exists():
        st.error(
            "No se encontraron los artefactos entrenados. "
            "Ejecuta primero `python preparar_y_entrenar.py` en la terminal."
        )
        st.stop()

    df_catalogo = cargar_catalogo()
    modelo_rating, vectorizador_rec, buscador_rec, metricas = cargar_modelos()

    df_filtrado = renderizar_barra_lateral(df_catalogo)

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Explorador de Mercado",
            "🎯 Recomendador Inteligente",
            "🔮 Simulador de Puntuación (ML)",
        ]
    )

    with tab1:
        pestana_explorador(df_filtrado)
    with tab2:
        pestana_recomendador(df_catalogo, vectorizador_rec, buscador_rec)
    with tab3:
        pestana_simulador(df_catalogo, modelo_rating, metricas)


if __name__ == "__main__":
    main()