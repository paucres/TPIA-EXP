import math
from pathlib import Path
import gradio as gr
import httpx
import joblib
import pandas as pd

DIRECTORIO_ARTEFACTOS = Path("artefactos_clase1")
URL_OLLAMA_BASE = "http://localhost:11434"
MODELOS_LOCALES_SUGERIDOS = [
    "gemma3:4b",
    "gemma3:1b",
    "mistral:7b",
    "qwen2.5:3b",
]


class MotorCatalogoRAG:
    def __init__(self, directorio_artefactos: Path) -> None:
        self.df_catalogo = pd.read_parquet(directorio_artefactos / "juegos_limpios.parquet")
        self.vectorizador = joblib.load(directorio_artefactos / "vectorizador_rec.joblib")
        self.buscador = joblib.load(directorio_artefactos / "buscador_rec.joblib")

    def _expandir_consulta_bilingue(self, consulta: str) -> str:
        diccionario_es_en = {
            "accion": "action",
            "acción": "action",
            "aventura": "adventure",
            "rol": "rpg role-playing",
            "estrategia": "strategy",
            "tactico": "tactical tactics",
            "táctico": "tactical tactics",
            "terror": "horror",
            "miedo": "horror",
            "fantasia": "fantasy",
            "fantasía": "fantasy",
            "oscura": "dark",
            "oscuro": "dark",
            "mundo abierto": "open world",
            "disparos": "shooter fps",
            "tiros": "shooter fps",
            "carreras": "racing",
            "coches": "racing car",
            "deportes": "sports",
            "futbol": "football soccer",
            "fútbol": "football soccer",
            "simulacion": "simulation",
            "simulación": "simulation",
            "puzles": "puzzle",
            "rompecabezas": "puzzle",
            "plataformas": "platformer",
            "lucha": "fighting",
            "pelea": "fighting",
            "historia": "story narrative",
            "narrativa": "story narrative",
            "multijugador": "multiplayer",
            "cooperativo": "cooperative co-op",
            "indie": "indie",
            "supervivencia": "survival",
            "zombis": "zombie zombies",
            "espacio": "space sci-fi",
            "ciencia ficcion": "sci-fi science fiction",
            "ciencia ficción": "sci-fi science fiction",
            "sigilo": "stealth",
            "construccion": "building city builder",
            "construcción": "building city builder",
            "gestion": "management",
            "gestión": "management",
            "guerra": "war military",
            "medieval": "medieval",
            "magia": "magic",
            "piratas": "pirate pirates",
            "turnos": "turn-based",
            "tiempo real": "real-time rts",
        }
        consulta_minusculas = consulta.lower()
        terminos_extra = [
            eng for esp, eng in diccionario_es_en.items() if esp in consulta_minusculas
        ]
        return f"{consulta} {' '.join(terminos_extra)}".strip()

    def recuperar_contexto(
        self,
        consulta: str,
        genero_filtro: str = "Todos",
        nota_minima: float = 0.0,
        top_k: int = 5,
    ) -> pd.DataFrame:
        subconjunto = self.df_catalogo[self.df_catalogo["rating"] >= nota_minima].copy()
        if genero_filtro != "Todos":
            subconjunto = subconjunto[subconjunto["genero_principal"] == genero_filtro]

        if subconjunto.empty:
            return pd.DataFrame()

        consulta_bilingue = self._expandir_consulta_bilingue(consulta)
        vector_consulta = self.vectorizador.transform([consulta_bilingue])
        matriz_subconjunto = self.vectorizador.transform(subconjunto["perfil_textual"])

        similitudes_tfidf = (matriz_subconjunto @ vector_consulta.T).toarray().ravel()

        palabras_clave = [
            p for p in consulta_bilingue.lower().split()
            if len(p) >= 3 and p not in {"para", "con", "los", "las", "del", "que", "juegos", "juego", "busco", "recomiendame", "mejor", "mejores"}
        ]
        perfiles_minusculas = subconjunto["perfil_textual"].str.lower()
        coincidencia_lexica = pd.Series(0.0, index=subconjunto.index)
        for palabra in set(palabras_clave):
            coincidencia_lexica += perfiles_minusculas.str.contains(palabra, regex=False).astype(float)

        puntuacion_hibrida = (similitudes_tfidf * 100) + (coincidencia_lexica * 12.0)
        subconjunto["similitud"] = puntuacion_hibrida.round(1)

        resultados = subconjunto.sort_values(by=["similitud", "rating"], ascending=[False, False]).head(top_k)
        columnas_vista = [
            "title",
            "anio_lanzamiento",
            "genero_principal",
            "platforms",
            "rating",
            "similitud",
            "summary",
        ]
        return resultados[columnas_vista].reset_index(drop=True)

    def formatear_evidencia_para_prompt(self, df_evidencia: pd.DataFrame, escala_maxima: float) -> str:
        if df_evidencia.empty:
            return "No se encontraron videojuegos en el catálogo que cumplan los criterios."

        lineas = []
        for _, fila in df_evidencia.iterrows():
            sinopsis_corta = str(fila["summary"])[:220].replace("\n", " ")
            lineas.append(
                f"- Título: {fila['title']} | Año: {fila['anio_lanzamiento']} | "
                f"Género: {fila['genero_principal']} | Plataformas: {fila['platforms']} | "
                f"Nota: {fila['rating']:.2f}/{escala_maxima:.0f} | Sinopsis: {sinopsis_corta}..."
            )
        return "\n".join(lineas)

def extraer_texto_plano(contenido: str | list | dict) -> str:
    if isinstance(contenido, str):
        return contenido
    if isinstance(contenido, list):
        fragmentos = [
            bloque.get("text", str(bloque)) if isinstance(bloque, dict) else str(bloque)
            for bloque in contenido
        ]
        return " ".join(fragmentos)
    if isinstance(contenido, dict):
        return contenido.get("text", str(contenido))
    return str(contenido)


def obtener_modelos_ollama_instalados() -> list[str]:
    try:
        with httpx.Client(timeout=3.0) as cliente_http:
            respuesta = cliente_http.get(f"{URL_OLLAMA_BASE}/api/tags")
            if respuesta.status_code == 200:
                modelos = [m["name"] for m in respuesta.json().get("models", [])]
                if modelos:
                    return modelos
    except Exception:
        pass
    return MODELOS_LOCALES_SUGERIDOS

def consultar_ollama_local(
    mensajes: list[dict],
    modelo: str,
) -> str:
    url = f"{URL_OLLAMA_BASE}/api/chat"
    carga_util = {
        "model": modelo,
        "messages": mensajes,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 512,
            "num_ctx": 2048,
        },
    }

    tiempos_espera = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
    with httpx.Client(timeout=tiempos_espera) as cliente_http:
        respuesta = cliente_http.post(url, json=carga_util)
        if respuesta.status_code != 200:
            raise RuntimeError(f"HTTP {respuesta.status_code}: {respuesta.text}")
        datos = respuesta.json()
        return datos["message"]["content"]

def generar_respuesta_asistente(
    mensaje_usuario: str,
    historial_chat: list[dict],
    genero_filtro: str,
    nota_minima: float,
    modelo_local: str,
    motor_rag: MotorCatalogoRAG,
    escala_maxima: float,
) -> tuple[list[dict], str, pd.DataFrame]:
    if not mensaje_usuario.strip():
        return historial_chat, "", pd.DataFrame()

    df_evidencia = motor_rag.recuperar_contexto(
        consulta=mensaje_usuario,
        genero_filtro=genero_filtro,
        nota_minima=nota_minima,
        top_k=5,
    )
    contexto_textual = motor_rag.formatear_evidencia_para_prompt(df_evidencia, escala_maxima)

    instrucciones_sistema = (
        "Eres un asistente experto en la industria del videojuego ejecutándose en local. "
        "El usuario te preguntará en español y recibirás una lista de videojuegos recuperados del catálogo (en inglés). "
        "Utiliza SIEMPRE los registros proporcionados para responder en español de forma clara y estructurada, "
        "traduciendo o resumiendo sus características."
    )

    mensajes_llm = [{"role": "system", "content": instrucciones_sistema}]
    for turno in historial_chat[-4:]:
        texto_turno = extraer_texto_plano(turno.get("content", ""))
        mensajes_llm.append({"role": turno["role"], "content": texto_turno})

    prompt_aumentado = (
        f"Pregunta del usuario: {mensaje_usuario}\n\n"
        f"Registros recuperados del catálogo:\n{contexto_textual}"
    )
    mensajes_llm.append({"role": "user", "content": prompt_aumentado})

    try:
        texto_respuesta = consultar_ollama_local(mensajes_llm, modelo_local)
    except httpx.ConnectError:
        texto_respuesta = (
            "⚠️ **No se pudo conectar con el servidor local de Ollama (`localhost:11434`).**\n"
            f"Asegúrate de tener Ollama abierto y haber ejecutado `ollama pull {modelo_local}` en tu terminal.\n\n"
            f"**Resultados directos recuperados del catálogo (TF-IDF):**\n{contexto_textual}"
        )
    except Exception as error:
        detalle_error = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
        texto_respuesta = (
            f"⚠️ Error en el modelo local ({detalle_error}).\n\n"
            f"**Resultados directos recuperados del catálogo:**\n{contexto_textual}"
        )

    nuevo_historial = historial_chat + [
        {"role": "user", "content": mensaje_usuario},
        {"role": "assistant", "content": texto_respuesta},
    ]

    tabla_visible = df_evidencia.drop(columns=["summary"], errors="ignore")
    return nuevo_historial, "", tabla_visible


def refrescar_desplegable_modelos() -> gr.Dropdown:
    modelos = obtener_modelos_ollama_instalados()
    return gr.Dropdown(choices=modelos, value=modelos[0])


def construir_interfaz() -> gr.Blocks:
    if not DIRECTORIO_ARTEFACTOS.exists():
        raise FileNotFoundError(
            "No existe la carpeta 'artefactos_clase1'. Ejecuta primero `preparar_y_entrenar.py`."
        )

    motor_rag = MotorCatalogoRAG(DIRECTORIO_ARTEFACTOS)
    lista_generos = ["Todos"] + sorted(motor_rag.df_catalogo["genero_principal"].unique().tolist())
    modelos_iniciales = obtener_modelos_ollama_instalados()

    escala_maxima = float(math.ceil(motor_rag.df_catalogo["rating"].max()))
    nota_por_defecto = round(float(motor_rag.df_catalogo["rating"].median()), 1)

    with gr.Blocks(title="GameCopilot Local RAG - Experto IA") as demo:
        gr.Markdown(
            "# 💻 GameCopilot: Asistente RAG Tabular 100 % Local\n"
            "Privacidad y soberanía total: recuperación mediante **TF-IDF + filtros estructurados** "
            "e inferencia generativa ejecutada en tu propio equipo con **Ollama**."
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ Configuración del Modelo Local")
                modelo_local = gr.Dropdown(
                    label="Modelo Local (Ollama)",
                    choices=modelos_iniciales,
                    value=modelos_iniciales[0],
                    allow_custom_value=True,
                )
                boton_refrescar = gr.Button("🔄 Detectar modelos instalados", size="sm")
                genero_filtro = gr.Dropdown(
                    label="Filtrar por género principal",
                    choices=lista_generos,
                    value="Todos",
                )
                nota_minima = gr.Slider(
                    label=f"Puntuación mínima (0-{escala_maxima:.0f})",
                    minimum=0.0,
                    maximum=escala_maxima,
                    value=nota_por_defecto,
                    step=0.25,
                )
                boton_limpiar = gr.Button("🗑️ Limpiar conversación", variant="secondary")

            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    label="Asistente Analista Local",
                    height=380,
                )
                with gr.Row():
                    caja_mensaje = gr.Textbox(
                        label="Tu consulta",
                        placeholder="Ej: Recomiéndame juegos de rol con mundo abierto y buena nota...",
                        scale=4,
                    )
                    boton_enviar = gr.Button("Enviar", variant="primary", scale=1)

                gr.Examples(
                    examples=[
                        ["¿Qué juegos de acción o aventura tienen mejor valoración?"],
                        ["Busco juegos tácticos o de estrategia para PC"],
                        ["Compara los títulos de terror o fantasía oscura más destacados"],
                    ],
                    inputs=caja_mensaje,
                    label="Ejemplos rápidos",
                )

                gr.Markdown("### 🔍 Evidencia Recuperada (Grounding del Catálogo)")
                tabla_evidencia = gr.Dataframe(
                    label="Registros exactos inyectados en el prompt local",
                    interactive=False,
                )

        boton_refrescar.click(fn=refrescar_desplegable_modelos, outputs=modelo_local)

        entradas_evento = [caja_mensaje, chatbot, genero_filtro, nota_minima, modelo_local]
        salidas_evento = [chatbot, caja_mensaje, tabla_evidencia]

        boton_enviar.click(
            fn=lambda msg, hist, gen, nota, mod: generar_respuesta_asistente(
                msg, hist, gen, nota, mod, motor_rag, escala_maxima
            ),
            inputs=entradas_evento,
            outputs=salidas_evento,
        )
        caja_mensaje.submit(
            fn=lambda msg, hist, gen, nota, mod: generar_respuesta_asistente(
                msg, hist, gen, nota, mod, motor_rag, escala_maxima
            ),
            inputs=entradas_evento,
            outputs=salidas_evento,
        )
        boton_limpiar.click(fn=lambda: ([], "", pd.DataFrame()), outputs=salidas_evento)

    return demo


if __name__ == "__main__":
    aplicacion = construir_interfaz()
    aplicacion.launch(theme=gr.themes.Soft())