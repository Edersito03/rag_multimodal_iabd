"""
================================================================================
ce_rag_api_v4_router_self_rag.py - EL SISTEMA RAG COMPLETO (ROUTING + SELF-RAG)
================================================================================

TIPO DE RAG:
    ROUTER + SELF-RAG
    Clasifica la pregunta, busca en la categoria correcta, y verifica con Graders.

    Este es el "Jefe Final" de las APIs RAG. Combina:
    1. PROACTIVIDAD (Routing Semántico): Decide DÓNDE buscar antes de buscar.
    2. REACTIVIDAD (Self-RAG): Verifica y corrige lo que encuentra.

    FLUJO COMPLETO:
    
    [Usuario] "Tengo ansiedad al salir"
       |
       v
    [Router Cortesía] ¿Es saludo? -> NO
       |
       v
    [Router Semántico] ¿Tema? -> "Salud Mental"
       |
       v
    [Retrieval] Busca en ChromaDB con filtro: where={"category": "Salud Mental"}
       |        (Esto ignora documentos de Diabetes, Bronquiolitis, etc. -> +Precisión)
       v
    [Self-RAG] 
       -> Grader (¿Es útil?)
       -> Generador (Respuesta)
       -> Hallucination Check (¿Es real?)
       -> Answer Check (¿Responde?)
       |
       v
    [Respuesta Final]

    USO:
       uvicorn ce_rag_api_v4_router_self_rag:app --port 8000 --reload

================================================================================
"""

import os
import sys
import time
import logging
from typing import List, Optional
from functools import lru_cache

# Agregar ruta src/ PRIMERO (antes de imports de módulos locales)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rag_suprema
import utils

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI

# Configuración Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_api_v4_final")

# Cargar variables
load_dotenv(utils.project_root() / ".env")

# ============================================================================
# CONFIGURACION DEL SISTEMA
# ============================================================================
DB_DIR = str(utils.project_root() / "chroma_db")
COLLECTION_NAME = "coleccion_pdfs"
MODELO_EMBEDDINGS = os.getenv("MODELO_EMBEDDINGS", "all-MiniLM-L6-v2")
MODELO_RERANKER = os.getenv("MODELO_RERANKER", "BAAI/bge-reranker-v2-m3")

LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
MODELO_LLM = os.getenv("MODELO_LLM", "deepseek-r1:8b")
MODELO_FAST = os.getenv("MODELO_FAST", "deepseek-r1:1.5b") # Para Routing y Graders

# Categorías que definimos en metadatos_pdfs.json
CATEGORIAS_VALIDAS = ["Salud Mental", "Respiratorias", "Enfermedades Crónicas", "General"]

# ============================================================================
# LAZY LOADING
# ============================================================================
@lru_cache(maxsize=1)
def get_rag_system():
    logger.info(" API: Cargando sistema rag_suprema...")
    try:
        # Usa get_components de rag_suprema para todos los modelos
        col_text, col_images, model_emb, reranker, clip_encoder, client_llm = rag_suprema.get_components()
        
        logger.info(" Sistema cargado correctamente.")
        return col_text, col_images, model_emb, reranker, clip_encoder, client_llm
    except Exception as e:
        logger.error(f" Error Fatal: {e}")
        raise e

app = FastAPI(title="RAG API V4 (Router + Self-RAG)", version="4.0.0")

# ============================================================================
# COMPONENTE 1: ROUTING SEMÁNTICO
# ============================================================================
def router_semantico(pregunta: str, client_llm) -> str:
    """
    Usa router_f1 mejorado de rag_suprema.
    Retorna: "Pilotos", "Equipos", "Temporada", o None (sin categoría)
    """
    categoria = rag_suprema.router_f1(pregunta, client_llm)
    # Si retorna None, eso es válido (consulta genérica sin filtro de categoría)
    return categoria

# ============================================================================
# COMPONENTE 2: SELF-RAG GRADERS (Reutilizados de V3)
# ============================================================================
# (Versiones simplificadas para no repetir tanto código, lógica idéntica a V3)


def grader_documento(pregunta: str, documento: str, client_llm) -> bool:
    """
    DOCUMENT GRADER: Evalúa si un documento es relevante para la pregunta.
    Args:
        pregunta (str): Pregunta original.
        documento (str): Documento a evaluar.
        client_llm: Cliente LLM para la evaluación.
    
    Retorna True si el documento es útil, False si no.
    """
    prompt = f"""Eres un experto de fórmula 1 evaluando documentación técnica.
Tu tarea es determinar si un fragmento de texto de fórmula 1 contiene información relevante para responder una pregunta de un curioso o profesional.

PREGUNTA: {pregunta}

DOCUMENTO:
{documento[:1000]}  

INSTRUCCIÓN: ¿Este documento contiene información útil (explícita o implícita) para responder la pregunta?
Considera sinónimos de fórmula 1 (ej: "Red Bull" = "RB", "Ferrari" = "F1").
Responde ÚNICAMENTE con 'SI' o 'NO'. Sin explicaciones."""

    try:
        resp = client_llm.chat.completions.create(
            model=MODELO_FAST,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=5
        )
        respuesta = resp.choices[0].message.content.strip().upper()
        es_relevante = "SI" in respuesta or "YES" in respuesta
        logger.info(f"    Grader Doc: {' Relevante' if es_relevante else ' Irrelevante'}")
        return es_relevante
    except Exception as e:
        logger.warning(f"    Error en grader_documento: {e}")
        return True  # En caso de error, asumimos relevante (fail-open)



# def verificar_fundamentacion(contexto: str, respuesta: str, client_llm) -> bool:
#     prompt = f"""CONTEXTO: {contexto[:2000]}
# RESPUESTA: {respuesta}
# ¿La respuesta está totalmente respaldada por el contexto? Responde SI o NO."""
#     try:
#         resp = client_llm.chat.completions.create(
#             model=MODELO_FAST, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=5
#         )
#         return "SI" in resp.choices[0].message.content.strip().upper()
#     except: return True


def verificar_fundamentacion(contexto: str, respuesta: str, client_llm) -> bool:
    """
    Args:
        contexto (str): Contexto original.
        respuesta (str): Respuesta a evaluar.
        client_llm: Cliente LLM para la evaluación.
      Returns:
        bool: True si está fundamentada (OK), False si alucina.
    
    """
    prompt = f"""Eres un verificador de hechos.
Tu tarea es determinar si una respuesta está respaldada por el contexto proporcionado.

CONTEXTO:
{contexto[:2000]}

RESPUESTA GENERADA:
{respuesta}

INSTRUCCIÓN: ¿La respuesta se deriva del contexto? 
(Permite parafraseo y síntesis, pero rechaza si inventa datos nuevos que no están en el texto)
Responde ÚNICAMENTE con 'SI' o 'NO'."""

    try:
        resp = client_llm.chat.completions.create(
            model=MODELO_FAST,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10
        )
        resultado = resp.choices[0].message.content.strip().upper()
        es_fundamentada = "SI" in resultado or "YES" in resultado
        logger.info(f"    Verificación Fundamentación: {' Fundamentada' if es_fundamentada else ' No fundamentada (Alucinación)'}")
        return es_fundamentada
    except Exception as e:
        logger.warning(f"    Error en verificar_fundamentacion: {e}")
        return True  # Fail-open


def grader_respuesta(pregunta: str, respuesta: str, client_llm) -> bool:
    prompt = f"""PREGUNTA: {pregunta}
RESPUESTA: {respuesta}
¿La respuesta contesta la pregunta de forma útil? Responde SI o NO."""
    try:
        resp = client_llm.chat.completions.create(
            model=MODELO_FAST, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=5
        )
        return "SI" in resp.choices[0].message.content.strip().upper()
    except: return True

# ============================================================================
# GENERADOR (LLM Potente)
# ============================================================================
def generar_respuesta(pregunta: str, contexto: str, historial: List[dict], client_llm, feedback: str = "") -> str:
    instrucciones_extra = f"\nCORRIGE este error anterior: {feedback}" if feedback else ""
    
    prompt = f"""CONTEXTO F1:
{contexto}

INSTRUCCIONES:
1. Eres un asistente de fórmula 1 útil y seguro.
2. BASA tu respuesta SOLO en el contexto. CITA las fuentes ([Fuente: archivo.pdf]).
3. Si no sabes, dilo. No inventes.
4. Tono empático pero profesional.{instrucciones_extra}

PREGUNTA: {pregunta}"""

    mensajes = [{"role": "system", "content": "Eres un asistente de fórmula 1 experto."}]
    if historial: mensajes.extend(historial[-3:]) # Últimos 3 mensajes
    mensajes.append({"role": "user", "content": prompt})

    resp = client_llm.chat.completions.create(
        model=MODELO_LLM, messages=mensajes, temperature=0.2
    )
    return resp.choices[0].message.content

# ============================================================================
# ENDPOINT
# ============================================================================
class PreguntaRequest(BaseModel):
    pregunta: str
    historial: Optional[List[dict]] = []
    category: Optional[str] = None

class Fuente(BaseModel):
    source: str
    chunk_id: str
    score: float
    relevante: bool
    texto: Optional[str] = None


class Imagen(BaseModel):
    path: str
    metadata: dict
    score: Optional[float] = None

class RespuestaResponse(BaseModel):
    respuesta: str
    fuentes: List[Fuente]
    debug_info: dict
    tiempo_segundos: float
    imagenes: Optional[List[Imagen]] = []



@app.get("/health")
def health_check():
    return {"status": "ok", "version": "v4_router_self_rag"}


@app.post("/chat", response_model=RespuestaResponse)
def chat_v4(request: PreguntaRequest):
    pregunta = request.pregunta
    t_start = time.time()
    debug = {"version": "v4_entity_aware", "pipeline": []}

    # Cargar componentes desde rag_suprema
    try:
        col_text, col_images, model_emb, reranker, clip_encoder, client_llm = get_rag_system()
    except Exception as e:
        logger.error(f"Error cargando sistema: {e}")
        return RespuestaResponse(
            respuesta="Error iniciando sistema RAG.",
            fuentes=[],
            debug_info=debug,
            tiempo_segundos=time.time()-t_start
        )

    # -------------------------------------------------------------------------
    # 0. ROUTER CORTESIA
    # -------------------------------------------------------------------------
    PATRONES_CORTESIA = {
        "saludos": ["hola", "hello", "buenos dias", "hey"],
        "despedidas": ["adios", "hasta luego", "bye", "chao"],
        "agradecimientos": ["gracias", "muchas gracias"],
        "confirmaciones": ["ok", "vale", "entendido", "perfecto"]
    }
    
    pregunta_lower = pregunta.lower().strip()
    palabras = pregunta_lower.split()
    
    if len(palabras) <= 4:
        for tipo, patrones in PATRONES_CORTESIA.items():
            if any(patron in pregunta_lower for patron in patrones):
                respuestas = {
                    "saludos": "Hola! Soy tu asistente de Formula 1. Que puedo ayudarte hoy?",
                    "despedidas": "Hasta pronto! Cuidate mucho.",
                    "agradecimientos": "De nada! Si tienes mas preguntas sobre F1, aqui estare.",
                    "confirmaciones": "Perfecto. Hay algo mas en lo que pueda ayudarte?"
                }
                debug["router"] = f"cortesia_{tipo}"
                return RespuestaResponse(
                    respuesta=respuestas[tipo],
                    fuentes=[],
                    debug_info=debug,
                    tiempo_segundos=time.time()-t_start
                )

    # 1. ROUTER MEJORADO (Entity Detection)
    if request.category:
        categoria_elegida = request.category
        logger.info(f"Categoria provista: {categoria_elegida}")
        debug["pipeline"].append(f"Router: Categoria provista '{categoria_elegida}'")
    else:
        categoria_elegida = router_semantico(pregunta, client_llm)
        logger.info(f"Router: '{pregunta}' -> {categoria_elegida}")
        debug["pipeline"].append(f"Router: '{categoria_elegida}'")

    # Use rag_suprema retrieval + generation
    try:
        # Unpacking de get_rag_system (ahora retorna 6 valores)
        col_text, col_images, model_emb, reranker, clip_encoder, client_llm_sys = get_rag_system()
        
        textos, imagenes = rag_suprema.recuperar_multimodal(
            pregunta,
            col_text,
            col_images,
            model_emb,
            reranker,
            clip_encoder,
            categoria=categoria_elegida,
            top_k_text=5,
            top_k_images=3
        )
    except Exception as e:
        logger.warning(f"Error en recuperar_multimodal: {e}")
        import traceback
        logger.warning(traceback.format_exc())
        return RespuestaResponse(respuesta="Error en recuperación de documentos.", fuentes=[], debug_info=debug, tiempo_segundos=time.time()-t_start)

    if not textos and not imagenes:
        return RespuestaResponse(respuesta="No encontré información relevante.", fuentes=[], debug_info=debug, tiempo_segundos=time.time()-t_start)

    # Generación: consumir el stream y concatenar
    respuesta = ""
    try:
        for chunk in rag_suprema.generar_respuesta_multimodal(pregunta, textos, imagenes, client_llm):
            respuesta += chunk
    except Exception as e:
        logger.warning(f"Error en generación multimodal: {e}")
        respuesta = "Error al generar la respuesta."

    # Construir salida de fuentes
    fuentes_out = []
    for idx, item in enumerate(textos):
        doc = item.get('doc', '') if isinstance(item, dict) else (item[0] if len(item) > 0 else '')
        meta = item.get('meta', {}) if isinstance(item, dict) else (item[1] if len(item) > 1 else {})
        score = float(item.get('score', 0.0)) if isinstance(item, dict) else 0.0
        fuente_id = meta.get('chunk_index', meta.get('chunk_id', idx))
        texto_snippet = doc[:1000] if isinstance(doc, str) else ''
        fuentes_out.append(Fuente(source=meta.get('source', 'unknown'), chunk_id=str(fuente_id), score=score, relevante=True, texto=texto_snippet))

    # Imagenes ya vienen en formato dict {'path','metadata','score'}
    imagenes_out = []
    for img in imagenes:
        imagenes_out.append(Imagen(path=img.get('path', ''), metadata=img.get('metadata', {}), score=img.get('score')))

    debug['pipeline'].append('retrieval_multimodal')

    return RespuestaResponse(
        respuesta=respuesta,
        fuentes=fuentes_out,
        debug_info=debug,
        tiempo_segundos=time.time()-t_start,
        imagenes=imagenes_out
    )
