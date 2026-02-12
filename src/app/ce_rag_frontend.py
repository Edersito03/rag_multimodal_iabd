"""
================================================================================
ce_rag_frontend.py - INTERFAZ GRAFICA DEL CHATBOT
================================================================================

Este script es la "cara visible" del sistema. No tiene inteligencia propia,
simplemente conecta con el Backend (API) que esta en el puerto 8000.

COMO USAR:
1. En una terminal, lanza el backend:
   uvicorn api.api_backend:app --reload --port 8000

2. En otra terminal, lanza este frontend:
   streamlit run app/ce_rag_frontend.py

================================================================================
ESTRUCTURA DE DATOS DEL CHAT
================================================================================

Cada mensaje se guarda como un diccionario con este formato:

    {"role": "user", "content": "¿Qué es la diabetes?"}
    {"role": "assistant", "content": "La diabetes es...", "fuentes": [...]}

Donde:
    - role: Quien habla ("user" = usuario, "assistant" = chatbot)
    - content: El texto del mensaje
    - fuentes: (Solo en respuestas) De donde saco la informacion

El historial completo se guarda en st.session_state.mensajes:

    [
        {"role": "assistant", "content": "Hola!"},
        {"role": "user", "content": "¿Qué es diabetes?"},
        {"role": "assistant", "content": "La diabetes es...", "fuentes": [...]},
        ...
    ]

================================================================================
"""

import streamlit as st    # Libreria para crear interfaces web
import requests  # Libreria para hacer peticiones HTTP a la API
import os

# ============================================================================
# CONFIGURACION
# ============================================================================
# Direccion donde esta el backend (API)
API_URL = "http://localhost:8000"
BASE_DIR = os.path.dirname(__file__)
IMAGE_PATH = os.path.join(BASE_DIR, "assets", "logo_f1.png")

# Configuracion de la pagina web
# Esto se ejecuta UNA vez al cargar la pagina
st.set_page_config(
    page_title="Asistente de la Fórmula 1",  # Titulo en la pestana del navegador
    page_icon="assets/logo_f1_square.png",        # Imagen de la pestana
    layout="centered"                   # Diseño centrado
)
st.image(IMAGE_PATH, use_column_width=False)  # Imagen de la F1 o del logo de tu asistente

# ============================================================================
# BARRA LATERAL
# ============================================================================
# with st.sidebar: -> todo lo que va dentro aparece en la barra izquierda
with st.sidebar:
    st.title("Panel de Control")
    st.caption("Estado de la API y opciones")
    st.markdown("---") # Linea horizontal

    
    # HEALTH CHECK: Verificar si la API esta funcionando
    # Hacemos una peticion GET a /health y vemos si responde
    try:
        res = requests.get(f"{API_URL}/health", timeout=2)
        if res.status_code == 200:
            st.success("Conectado a la API")   # Mensaje verde
        else:
            st.error("Error en API")           # Mensaje rojo
    except:
        st.error("API No detectada")
        st.info("Ejecuta 'uvicorn' en el puerto 8000")
    st.markdown("---")
    
    # BOTON PARA BORRAR EL HISTORIAL
    # st.button() devuelve True cuando el usuario hace clic
    if st.button("Borrar Historial"):
        st.session_state.mensajes = []  # Vaciar la lista de mensajes
        st.rerun()                       # Recargar la pagina
    st.markdown("---")

    # OPCION: permitir al usuario elegir una categoria para la busqueda
    categorias_disponibles = ["", "pilotos", "coches", "telemetria", "circuitos", "pdf"]
    sel_cat = st.selectbox("Categoria (opcional)", categorias_disponibles, index=0)
    st.session_state.selected_categoria = sel_cat

# ============================================================================
# CHAT PRINCIPAL
# ============================================================================

# Mensaje de bienvenida que se muestra al inicio
BIENVENIDA = """Hola! Soy tu Asistente de la Fórmula 1.
Estoy preparado para responder tus preguntas sobre la Fórmula 1 utilizando
la información más reciente y precisa disponible.
Estoy conectado a la API del backend.
Para más información, recuerda visitar las fuentes oficiales de F1."""

# INICIALIZAR EL HISTORIAL (Solo la primera vez)
# st.session_state = memoria que persiste entre interacciones
# Sin esto, cada vez que el usuario escribe algo, se perdería todo
if "mensajes" not in st.session_state:
    st.session_state.mensajes = [{"role": "assistant", "content": BIENVENIDA}]

# Titulos de la pagina
st.title("Asistente Profesional de Fórmula 1")
st.caption("Pregunta lo que necesites sobre Fórmula 1 🏎")
st.markdown("""
<style>
    .stApp {background-color: #0d0d0d;} /* Fondo oscuro tipo circuito nocturno */
    .css-1d391kg {color: #ffffff;}      /* Texto blanco */
</style>
""", unsafe_allow_html=True)


# ============================================================================
# PASO 1: PINTAR EL HISTORIAL DE MENSAJES
# ============================================================================
# Cada vez que Streamlit recarga, pintamos TODOS los mensajes guardados
# Esto mantiene visible la conversacion anterior

for msg in st.session_state.mensajes:
    # msg es un diccionario: {"role": "user", "content": "Hola"}
    # msg["role"] puede ser "user" o "assistant"
    
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])  # Mostrar el texto del mensaje
        
        # Si el mensaje tiene fuentes (de donde saco la info), mostrarlas
        if "fuentes" in msg and msg["fuentes"]:
            with st.expander("Fuentes consultadas"):
                for src in msg["fuentes"]:
                    archivo = src.get('archivo', '?')
                    chunk_id = src.get('chunk_id', '')
                    score = src.get('score', None)
                    texto_chunk = src.get('texto', '')
                    
                    info = f" **{archivo}**"
                    if chunk_id:
                        info += f" (chunk: {chunk_id})"
                    if score is not None:
                        info += f" | Score: {score:.3f}"
                    st.markdown(info)
                    
                    # Si hay texto del chunk, mostrarlo
                    if texto_chunk:
                        st.caption(f"_{texto_chunk}_")

# ============================================================================
# PASO 2: CAPTURAR LA PREGUNTA DEL USUARIO
# ============================================================================
# st.chat_input() muestra una caja de texto en la parte inferior
if pregunta := st.chat_input("Escribe tu pregunta de F1..."):
    
    
    # 1. Guardar la pregunta en el historial (memoria)
    st.session_state.mensajes.append({"role": "user", "content": pregunta})
    
    # 2. Mostrar la pregunta inmediatamente en pantalla
    with st.chat_message("user"):
        st.markdown(pregunta)

    # =========================================================================
    # PASO 3: LLAMAR A LA API Y MOSTRAR LA RESPUESTA
    # =========================================================================
    
    # Crear burbuja del asistente. La respuesta la da el asistente  
    with st.chat_message("assistant"):
        # placeholder = espacio vacio que podemos actualizar despues
        placeholder = st.empty()
        placeholder.markdown("*Consultando información...*")  # Mensaje temporal
        
        try:
            # Preparar el historial para enviarlo a la API
            # La API necesita saber la conversacion previa para contexto

            #st.session_state.mensajes -  Los mensajes guardados en Streamlit
            # solo vamos a coger    {"role": m["role"], "content": m["content"]}  # Solo role y content
            historial_api = [
                {"role": m["role"], "content": m["content"]} 
                for m in st.session_state.mensajes
            ]
            
            # LLAMADA HTTP AL BACKEND
            # POST /chat con JSON: {"pregunta": "...", "historial": [...}

            # {
            #     "pregunta": "¿Qué es la diabetes?",
            #     "historial": [
            #         {"role": "assistant", "content": "Hola!"},
            #         {"role": "user", "content": "¿Qué es la diabetes?"}
            #     ]
            # }
            
            payload = {"pregunta": pregunta, "historial": historial_api}
            # Incluir categoria si el usuario la selecciono
            cat = st.session_state.get("selected_categoria", "")
            if cat:
                payload["category"] = cat

            resp = requests.post(
                f"{API_URL}/chat", 
                json=payload, 
                timeout=60  # Esperar maximo 60 segundos
            )
            
            # Si la API responde correctamente (codigo 200)
            if resp.status_code == 200:
                # Extraer datos del JSON de respuesta
                data = resp.json()
                
                texto = data.get("respuesta", "Error")
                fuentes = data.get("fuentes", [])
                tiempo = data.get("tiempo_segundos", 0)
                
                # Reemplazar "Consultando..." por la respuesta real
                placeholder.markdown(texto)
                
                # Mostrar cuanto tardo
                if tiempo > 0:
                    st.caption(f"Tiempo: {tiempo:.2f}s")
                
                # Mostrar las fuentes consultadas
                if fuentes:
                    with st.expander("Fuentes consultadas"):
                        for src in fuentes:
                            archivo = src.get('archivo', '?')
                            chunk_id = src.get('chunk_id', '')
                            score = src.get('score', None)
                            texto_chunk = src.get('texto', '')
                            relevante = src.get('relevante', None)  # V3: si pasó el grader
                            
                            # Mostrar info básica con indicador de relevancia
                            if relevante is True:
                                info = f" **{archivo}**"
                            elif relevante is False:
                                info = f" **{archivo}** _(descartado)_"
                            else:
                                info = f" **{archivo}**"
                            
                            # Si hay chunk_id, mostrarlo
                            if chunk_id:
                                info += f" (chunk: {chunk_id})"
                            
                            # Si hay score, mostrarlo
                            if score is not None:
                                info += f" | Score: {score:.3f}"
                            
                            st.markdown(info)
                            
                            # Si hay texto del chunk, mostrarlo en gris
                            if texto_chunk:
                                st.caption(f"_{texto_chunk}_")

                # Mostrar imágenes relacionadas (si la API las devuelve)
                imagenes = data.get("imagenes", [])
                if imagenes:
                    with st.expander("Imágenes relacionadas"):
                        for img in imagenes:
                            img_path = img.get('path', '')
                            score = img.get('score', None)
                            meta = img.get('metadata', {})
                            caption = meta.get('descripcion', meta.get('source', ''))
                            if score is not None:
                                caption = f"{caption} | Score: {score:.3f}"
                            # Intentar mostrar la imagen; si falla, mostrar enlace/archivo
                            try:
                                if img_path:
                                    st.image(img_path, caption=caption, use_column_width=True)
                                else:
                                    st.markdown(f"- {caption}")
                            except Exception:
                                st.markdown(f"- {caption} ({img_path})")
                
                # Mostrar debug_info de Self-RAG (V3)
                debug_info = data.get("debug_info", {})
                if debug_info:
                    with st.expander(" Debug Self-RAG"):
                        graders = debug_info.get("graders", {})
                        
                        if graders:
                            docs_rec = graders.get("docs_recuperados", "?")
                            docs_apr = graders.get("docs_aprobados", "?")
                            intentos = graders.get("intentos_totales", "?")
                            exito = graders.get("exito", None)
                            
                            st.markdown(f"**Docs recuperados:** {docs_rec}")
                            st.markdown(f"**Docs aprobados:** {docs_apr}")
                            
                            if intentos != "?":
                                st.markdown(f"**Intentos de generación:** {intentos}")
                            
                            if exito is True:
                                st.success(" Respuesta verificada")
                            elif exito is False:
                                st.warning(" No se pudo verificar la respuesta")
                        
                        # Mostrar tiempo total si está disponible
                        tiempo_debug = debug_info.get("tiempo_total", "")
                        if tiempo_debug:
                            st.caption(f"Tiempo total: {tiempo_debug}")

                # Guardar la respuesta en el historial
                # Asi aparecera cuando se recargue la pagina
                st.session_state.mensajes.append({
                    "role": "assistant",
                    "content": texto,
                    "fuentes": fuentes
                })
            
            else:
                # La API devolvio un error
                placeholder.error(f"Error {resp.status_code}: {resp.text}")
                
        except Exception as e:
            # No se pudo conectar con la API
            placeholder.error(f"Error de conexión: {e}")
            st.info("¿Has encendido la API?")
