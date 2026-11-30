from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RUTA_DATASET_HF = "hf://datasets/atalaydenknalbant/video-games-dataset/videogames_data.parquet"
DIRECTORIO_ARTEFACTOS = Path("artefactos_clase1")


def cargar_datos_crudos(ruta: str) -> pd.DataFrame:
    # Descarga y lectura directa del formato Parquet usando pyarrow y huggingface_hub
    return pd.read_parquet(ruta)


def normalizar_esquema_columnas(df: pd.DataFrame) -> pd.DataFrame:
    # Estandariza los nombres de columnas clave para evitar fallos si el esquema original varía
    df_norm = df.copy()
    df_norm.columns = [col.strip().lower().replace(" ", "_") for col in df_norm.columns]

    mapa_alias = {
        "title": ["name", "game_title", "titulo"],
        "rating": ["score", "user_score", "metascore", "puntuacion"],
        "genres": ["genre", "generos", "tags"],
        "platforms": ["platform", "plataformas", "console"],
        "release_date": ["released", "date", "release_year", "year"],
        "summary": ["description", "overview", "plot", "resumen"],
        "developer": ["developers", "studio", "publisher"],
    }

    for nombre_objetivo, candidatos in mapa_alias.items():
        if nombre_objetivo not in df_norm.columns:
            for candidato in candidatos:
                if candidato in df_norm.columns:
                    df_norm = df_norm.rename(columns={candidato: nombre_objetivo})
                    break

    # Si alguna columna opcional no existiera en el dataset, se crea con valores por defecto
    columnas_por_defecto = {
        "title": "Juego sin título",
        "genres": "Sin género",
        "platforms": "Desconocida",
        "summary": "",
        "developer": "Desconocido",
    }
    for col, valor in columnas_por_defecto.items():
        if col not in df_norm.columns:
            df_norm[col] = valor

    return df_norm


def limpiar_y_crear_caracteristicas(df: pd.DataFrame) -> pd.DataFrame:
    datos = df.copy()

    # 1. Eliminación de duplicados por título y registros sin variable objetivo (rating)
    datos = datos.drop_duplicates(subset=["title"]).copy()
    datos["rating"] = pd.to_numeric(datos["rating"], errors="coerce")
    datos = datos.dropna(subset=["rating"])
    datos = datos[datos["rating"] > 0].copy()

    # Si las notas están en escala 0-100 (ej. Metacritic), normalizamos a 0-10 para uniformidad
    if datos["rating"].max() > 10:
        datos["rating"] = datos["rating"] / 10.0

    # 2. Normalización de campos tipo lista o array (frecuentes en archivos Parquet)
    for col in ["genres", "platforms", "developer"]:
        datos[col] = datos[col].apply(
            lambda x: ", ".join(map(str, x)) if isinstance(x, (list, np.ndarray)) else str(x)
        )
        datos[col] = datos[col].replace({"None": "Desconocido", "nan": "Desconocido", "": "Desconocido"})

    datos["summary"] = datos["summary"].fillna("").astype(str)

    # 3. Ingeniería de características temporales
    if "release_date" in datos.columns:
        fechas = pd.to_datetime(datos["release_date"], errors="coerce")
        # Si release_date ya era un año numérico (ej. 2018), to_datetime puede fallar; lo rescatamos
        anios_numericos = pd.to_numeric(datos["release_date"], errors="coerce")
        datos["anio_lanzamiento"] = fechas.dt.year.fillna(anios_numericos)
    else:
        datos["anio_lanzamiento"] = np.nan

    anio_mediana = int(datos["anio_lanzamiento"].median()) if datos["anio_lanzamiento"].notna().any() else 2018
    datos["anio_lanzamiento"] = datos["anio_lanzamiento"].fillna(anio_mediana).astype(int)
    datos["antiguedad_anios"] = 2026 - datos["anio_lanzamiento"]

    # 4. Ingeniería de características estructurales y de texto
    datos["num_plataformas"] = datos["platforms"].apply(lambda x: len([p for p in x.split(",") if p.strip()]))
    datos["es_multiplataforma"] = (datos["num_plataformas"] > 1).astype(int)
    datos["num_generos"] = datos["genres"].apply(lambda x: len([g for g in x.split(",") if g.strip()]))
    datos["longitud_sinopsis"] = datos["summary"].str.len()

    # Extraemos el género y la plataforma principal (primer elemento) para análisis categórico
    datos["genero_principal"] = datos["genres"].apply(lambda x: x.split(",")[0].strip())
    datos["plataforma_principal"] = datos["platforms"].apply(lambda x: x.split(",")[0].strip())

    # Campo textual unificado para modelos NLP (TF-IDF)
    datos["perfil_textual"] = (
        datos["title"] + " | " + datos["genres"] + " | " + datos["platforms"] + " | " + datos["summary"]
    )

    return datos.reset_index(drop=True)


def entrenar_predictor_valoracion(datos: pd.DataFrame) -> tuple[Pipeline, dict]:
    columnas_numericas = ["anio_lanzamiento", "antiguedad_anios", "num_plataformas", "num_generos", "longitud_sinopsis"]
    columnas_categoricas = ["genero_principal", "plataforma_principal"]
    columna_texto = "perfil_textual"

    X = datos[columnas_numericas + columnas_categoricas + [columna_texto]]
    y = datos["rating"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Preprocesamiento heterogéneo: numérico + categórico + bolsa de palabras ponderada (TF-IDF)
    preprocesador = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), columnas_numericas),
            ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=25), columnas_categoricas),
            ("txt", TfidfVectorizer(max_features=400, stop_words="english", ngram_range=(1, 2)), columna_texto),
        ]
    )

    pipeline_modelo = Pipeline(
        steps=[
            ("preprocesamiento", preprocesador),
            ("regresor", LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=42, verbose=-1)),
        ]
    )

    pipeline_modelo.fit(X_train, y_train)
    predicciones = pipeline_modelo.predict(X_test)

    metricas = {
        "mae": round(float(mean_absolute_error(y_test, predicciones)), 3),
        "r2": round(float(r2_score(y_test, predicciones)), 3),
        "total_registros": len(datos),
    }
    return pipeline_modelo, metricas


def construir_motor_recomendacion(datos: pd.DataFrame) -> tuple[TfidfVectorizer, NearestNeighbors]:
    # Vectorizamos todo el catálogo para calcular similitud del coseno entre videojuegos
    vectorizador = TfidfVectorizer(max_features=1500, stop_words="english", ngram_range=(1, 2))
    matriz_tfidf = vectorizador.fit_transform(datos["perfil_textual"])

    buscador_vecinos = NearestNeighbors(n_neighbors=11, metric="cosine", algorithm="brute")
    buscador_vecinos.fit(matriz_tfidf)

    return vectorizador, buscador_vecinos


def ejecutar_flujo_entrenamiento() -> None:
    DIRECTORIO_ARTEFACTOS.mkdir(exist_ok=True)

    print("1. Descargando dataset desde Hugging Face...")
    df_crudo = cargar_datos_crudos(RUTA_DATASET_HF)

    print("2. Normalizando esquema y aplicando ingeniería de características...")
    df_normalizado = normalizar_esquema_columnas(df_crudo)
    df_limpio = limpiar_y_crear_caracteristicas(df_normalizado)

    print("3. Entrenando modelo predictivo LightGBM...")
    modelo_rating, metricas = entrenar_predictor_valoracion(df_limpio)
    print(f"   Métricas en test -> MAE: {metricas['mae']} | R2: {metricas['r2']}")

    print("4. Construyendo índice de recomendación por similitud semántica (TF-IDF)...")
    vectorizador_rec, buscador_rec = construir_motor_recomendacion(df_limpio)

    print("5. Guardando dataset limpio y artefactos serializados...")
    df_limpio.to_parquet(DIRECTORIO_ARTEFACTOS / "juegos_limpios.parquet", index=False)
    joblib.dump(modelo_rating, DIRECTORIO_ARTEFACTOS / "modelo_rating.joblib")
    joblib.dump(vectorizador_rec, DIRECTORIO_ARTEFACTOS / "vectorizador_rec.joblib")
    joblib.dump(buscador_rec, DIRECTORIO_ARTEFACTOS / "buscador_rec.joblib")
    joblib.dump(metricas, DIRECTORIO_ARTEFACTOS / "metricas.joblib")

    print("¡Proceso completado con éxito!")


if __name__ == "__main__":
    ejecutar_flujo_entrenamiento()