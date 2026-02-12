"""
================================================================================
21_rag_multimodal.py - RAG SUPREMO MULTIMODAL F1
================================================================================

FLUJO MULTIMODAL:
==================

Query Usuario: "¿Cómo es el Red Bull RB19 en curvas rápidas?"

1️⃣ ROUTING (texto)
   → Categoría: "Técnica_Coches"

2️⃣ RETRIEVAL DUAL:
   A) Buscar en textos (PDFs de reglamentos, análisis técnicos)
   B) Buscar en imágenes (fotos del RB19, telemetría)
   → CLIP permite que la query de texto encuentre imágenes relevantes

3️⃣ RERANKING HÍBRIDO:
   - Cross-Encoder para textos (ya lo tienes)
   - Similitud CLIP para imágenes
   - Combinar ambos rankings

4️⃣ GENERACIÓN ENRIQUECIDA:
   - Contexto textual (top 3 chunks)
   - Imágenes relevantes (top 2-3 con rutas)
   - LLM genera respuesta citando AMBOS

EJEMPLO DE RESPUESTA:
======================
"El Red Bull RB19 destaca en curvas rápidas gracias a su fondo plano 
agresivo [DOC 1] y suspensión delantera optimizada [DOC 2]. 

Ver imágenes de referencia:
[IMG 1] red_bull_rb19_silverstone_2023.jpg - Maggots-Becketts
[IMG 2] telemetria_rb19_curva8_barcelona.png - Datos de carga aerodinámica"

================================================================================
"""

import os
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI
import logging
from dotenv import load_dotenv
import time
from typing import List, Dict, Tuple
import numpy as np
import re

import utils
import utils2 as um

# Configuración
ENV_PATH = utils.project_root() / ".env"
load_dotenv(dotenv_path=ENV_PATH)

utils.setup_logging()
logger = logging.getLogger("rag_multimodal")

# Rutas y modelos
DB_DIR = str(utils.project_root() / "chroma_db")
COLLECTION_TEXT = os.getenv("COLLECTION_NAME", "coleccion_pdfs")
COLLECTION_IMAGES = os.getenv("COLLECTION_IMAGES", "f1_imagenes")

LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
MODELO_LLM = os.getenv("MODELO_LLM", "deepseek-r1:8b")
MODELO_ROUTER = os.getenv("MODELO_FAST", "deepseek-r1:1.5b")

MODELO_EMBEDDINGS = os.getenv("MODELO_EMBEDDINGS", "all-MiniLM-L6-v2")
MODELO_RERANKER = os.getenv("MODELO_RERANKER", "BAAI/bge-reranker-v2-m3")
MODELO_VISION = os.getenv("MODELO_VISION", "openai/clip-vit-base-patch32")

# Categorías F1
CATEGORIAS_F1 = [
    "Técnica_Coches",
    "Reglamento_Deportivo",
    "Circuitos",
    "Pilotos_Historia",
    "Estrategia_Carreras"
]


def get_components():
    """Carga y retorna componentes reutilizables:
    (col_text, col_images, model_emb, reranker, clip_encoder, client_llm)
    """
    client_db = chromadb.PersistentClient(path=DB_DIR)
    # coleccion de textos
    try:
        col_text = client_db.get_collection(COLLECTION_TEXT)
    except Exception:
        col_text = None

    # coleccion de imagenes
    try:
        col_images = client_db.get_collection(COLLECTION_IMAGES)
        logger.info(f"✓ Colección de imágenes '{COLLECTION_IMAGES}' cargada: {col_images.count()} elementos")
    except Exception as e:
        logger.warning(f"✗ Error cargando colección '{COLLECTION_IMAGES}': {e}")
        col_images = None

    # modelos
    try:
        model_emb = SentenceTransformer(MODELO_EMBEDDINGS)
    except Exception:
        model_emb = None

    try:
        reranker = CrossEncoder(MODELO_RERANKER)
    except Exception:
        reranker = None

    try:
        clip_encoder = um.CLIPImageEncoder(MODELO_VISION) if col_images else None
    except Exception:
        clip_encoder = None

    client_llm = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

    return col_text, col_images, model_emb, reranker, clip_encoder, client_llm


# ============================================================================
# ROUTING F1
# ============================================================================
def router_f1(pregunta: str, client_llm) -> str:
    """
    Enrutador mejorado con entity detection.
    
    Primero intenta detectar entidades (pilotos, equipos, años).
    Si lo logra, retorna la categoría correspondiente.
    Si no, usa LLM para clasificar (fallback).
    
    Categorías válidas (según metadatos_pdfs.json):
    - "Pilotos": para preguntas sobre pilotos
    - "Equipos": para preguntas sobre equipos/scuderías
    - "Temporada": para preguntas sobre años/temporadas específicas
    - None: para consultas genéricas (sin categoría)
    """
    # NIVEL 1: Entity Detection (rápido, preciso para queries nombradas)
    entity_type, entity_name = utils.detect_entity_type(pregunta)
    
    if entity_type == "Pilotos":
        logger.info(f"🏎️  Router (Entity): Pilotos [piloto: {entity_name}]")
        return "Pilotos"
    
    if entity_type == "Equipos":
        logger.info(f"🏎️  Router (Entity): Equipos [equipo: {entity_name}]")
        return "Equipos"
    
    if entity_type == "Temporada":
        logger.info(f"🏎️  Router (Entity): Temporada [año: {entity_name}]")
        return "Temporada"
    
    # NIVEL 2: LLM Fallback (para queries genéricas)
    # Si entity detection falla, no fuerza categoría (None = sin filtro)
    logger.info(f"🏎️  Router (Generic): Sin categoría específica")
    return None


# ============================================================================
# RETRIEVAL MULTIMODAL
# ============================================================================
def recuperar_multimodal(
    pregunta: str,
    col_text,
    col_images,
    model_emb,
    reranker,
    clip_encoder,
    categoria: str = None,
    top_k_text: int = 7,  # ↑ Aumentado de 5 a 7 para mejor recall
    top_k_images: int = 5  # ↑ Aumentado de 3 a 5 para mejor cobertura visual
) -> Tuple[List[Dict], List[Dict]]:
    """
    Búsqueda híbrida y segura: devuelve (textos_reranked, imagenes_ranked).
    Siempre inicializa y devuelve listas (nunca None).

    Maneja:
      - ausencia de colecciones
      - ausencia de modelos (model_emb, reranker, clip_encoder)
      - mismatch de dimensiones al consultar ChromaDB (intenta recargar modelo compatible)
    """
    import re
    textos_reranked: List[Dict] = []
    imagenes_ranked: List[Dict] = []

    # --------------------------
    # Preparar filtros y checks
    # --------------------------
    if col_text is None:
        logger.warning("Colección de texto no disponible → omitido retrieval textual")
    if col_images is None:
        logger.warning("Colección de imágenes no disponible → omitido retrieval visual")

    filtros_text = {"category": categoria} if categoria else None
    filtros_img = None
    if categoria:
        if "Técnica" in categoria:
            filtros_img = {"tipo": "coche"}
        elif "Circuitos" in categoria:
            filtros_img = {"tipo": "circuito"}

    # --------------------------
    # A) Recuperación de textos
    # --------------------------
    q_emb_text = None
    if col_text is not None and model_emb is not None:
        try:
            # intentamos generar el embedding de la query
            q_emb_text = utils.generar_embeddings(model_emb, [pregunta])
        except Exception as e:
            logger.warning(f"Fallo generando embedding con el modelo actual: {e}")
            q_emb_text = None

    # Intentar la query (si tenemos embedding)
    res_text = None
    if col_text is not None and q_emb_text is not None:
        try:
            res_text = col_text.query(
                query_embeddings=q_emb_text,
                n_results=top_k_text * 2,
                where=filtros_text
            )
        except Exception as e:
            msg = str(e)
            logger.warning(f"Error en col_text.query: {msg}")
            # Intentar detectar mismatch de dimensiones y recargar modelo compatible
            m = re.search(r"dimension of (\d+).*got (\d+)", msg)
            if m:
                expected_dim = int(m.group(1))
                got_dim = int(m.group(2))
                logger.warning(f"Dim mismatch detectado: expected {expected_dim}, got {got_dim}")
                # Mapeo rápido de dimensiones a modelos (ajusta según tus modelos disponibles)
                dim_model_map = {
                    384: "all-MiniLM-L6-v2",
                    1024: "Qwen/Qwen3-Embedding-0.6B",
                }
                nuevo_modelo = dim_model_map.get(expected_dim)
                if nuevo_modelo:
                    try:
                        logger.info(f"Cargando modelo compatible {nuevo_modelo} (esperado dim={expected_dim})")
                        model_emb = SentenceTransformer(nuevo_modelo)
                        q_emb_text = utils.generar_embeddings(model_emb, [pregunta])
                        # reintenta la query
                        res_text = col_text.query(
                            query_embeddings=q_emb_text,
                            n_results=top_k_text * 2,
                            where=filtros_text
                        )
                    except Exception as e2:
                        logger.error(f"Reintento fallido tras recargar modelo: {e2}")
                        res_text = None
                else:
                    logger.error("No hay mapeo a un modelo compatible para la dimensión esperada.")
                    res_text = None
            else:
                logger.error("Error en la query que no es mismatch de dimensión. Se omite retrieval textual.")
                res_text = None
    else:
        if col_text is not None and q_emb_text is None:
            logger.warning("No se generó embedding para la pregunta → omitido retrieval textual")

    # Procesar resultado textual (si lo hay)
    if res_text:
        try:
            docs_text = res_text.get('documents', [[]])[0]
            metas_text = res_text.get('metadatas', [[]])[0]
            distances = res_text.get('distances', [[]])[0] if 'distances' in res_text else None
            doc_ids = res_text.get('ids', [[]])[0] if 'ids' in res_text else []

            if docs_text:
                # Si tenemos reranker, usarlo; si no, usar similitud simple de Chroma (si viene)
                if reranker is not None:
                    pares = [[pregunta, doc] for doc in docs_text]
                    try:
                        scores = reranker.predict(pares)
                    except Exception as e:
                        logger.warning(f"Reranker fallo: {e}. Usando scores por distancia si están presentes.")
                        scores = None
                else:
                    scores = None

                # ===================================================================
                # ENTITY BOOSTER (Level 2: mejora precision)
                # ===================================================================
                entity_type, entity_name = utils.detect_entity_type(pregunta)
                entity_source_hint = None
                
                if entity_type == "Pilotos" and entity_name:
                    # Para un piloto, el source debería ser como "FirstName_LastName.pdf"
                    entity_source_hint = entity_name.replace(" ", "_")
                elif entity_type == "Equipos" and entity_name:
                    entity_source_hint = entity_name.replace(" ", "_")
                elif entity_type == "Temporada" and entity_name:
                    entity_source_hint = f"Temporada_{entity_name}"
                
                # Construir lista intermedia con score
                entries = []
                for idx, doc in enumerate(docs_text):
                    meta = metas_text[idx] if idx < len(metas_text) else {}
                    
                    # ===================================================================
                    # EXTRAE SOURCE DE METADATA O DEL ID DEL DOCUMENTO
                    # ===================================================================
                    # Primero intenta obtener source del metadata
                    source_from_meta = meta.get('source', '')
                    
                    # Si no hay source en metadata, extrae del ID
                    # Formato ID: "Charles_Leclerc_ch0" -> source: "Charles_Leclerc.pdf"
                    if not source_from_meta and idx < len(doc_ids):
                        doc_id = doc_ids[idx]
                        # Remove "_chX" suffix to get the source filename
                        match = re.match(r'(.+?)_ch\d+$', doc_id)
                        if match:
                            source_base = match.group(1)
                            # Reconstruct with .pdf extension
                            source_from_meta = source_base.replace('_', '_') + '.pdf'
                            meta['source'] = source_from_meta  # Add to meta for consistency
                    
                    if scores is not None:
                        s = float(scores[idx])
                    elif distances is not None and idx < len(distances):
                        s = float(1.0 - distances[idx])  # convertir distancia -> similitud
                    else:
                        s = 0.0
                    
                    # ✨ BOOST si el source del documento contiene la entidad
                    if entity_source_hint and source_from_meta:
                        source_lower = source_from_meta.lower()
                        if entity_source_hint.lower() in source_lower:
                            s += 0.5  # Boost masivo para matches specificos
                            logger.info(f"⚡ Entity Boost [+0.5]: {source_from_meta} matches {entity_source_hint}")
                    
                    entries.append((s, doc, meta))

                # Ordenar por score descendente y cortar top_k_text
                entries_sorted = sorted(entries, key=lambda x: x[0], reverse=True)[:top_k_text]
                for s, d, m in entries_sorted:
                    textos_reranked.append({
                        "doc": d,
                        "meta": m,
                        "score": float(s)
                    })
        except Exception as e:
            logger.error(f"Error procesando resultados textuales: {e}")

    # --------------------------
    # B) Recuperación de imágenes (CLIP)
    # --------------------------
    if col_images is not None and clip_encoder is not None:
        # verificar interfaz mínima
        if not hasattr(clip_encoder, "encode_text"):
            logger.warning("clip_encoder no tiene método encode_text → omitido retrieval de imágenes")
        else:
            try:
                q_emb_clip = clip_encoder.encode_text(pregunta)
                # Muchas implementaciones devuelven numpy array; convertir a lista para Chroma
                if hasattr(q_emb_clip, "tolist"):
                    q_emb_clip_list = q_emb_clip.tolist()
                else:
                    q_emb_clip_list = list(q_emb_clip)

                try:
                    res_images = col_images.query(
                        query_embeddings=[q_emb_clip_list],
                        n_results=top_k_images,
                        where=filtros_img
                    )
                except Exception as e:
                    logger.warning(f"Error consultando colección de imágenes: {e}")
                    res_images = None

                if res_images:
                    docs_img_metas = res_images.get('metadatas', [[]])[0]
                    dists = res_images.get('distances', [[]])[0] if 'distances' in res_images else None

                    # Entity boost para imágenes (igual que para textos)
                    entity_type, entity_name = utils.detect_entity_type(pregunta)
                    entity_source_hint = None
                    
                    if entity_type == "Pilotos" and entity_name:
                        entity_source_hint = entity_name.replace(" ", "_")
                    elif entity_type == "Equipos" and entity_name:
                        entity_source_hint = entity_name.replace(" ", "_")

                    for i, meta in enumerate(docs_img_metas):
                        score = 0.0
                        if dists is not None and i < len(dists):
                            # ChromaDB ordena por distancia ascendente
                            # Para vectores normalizados: distancia coseno en [0, 1]
                            dist_val = float(dists[i])
                            # Score = 1 / (1 + distancia) → rango [0.5, 1] para dist en [0, ∞]
                            score = 1.0 / (1.0 + max(0, dist_val))
                        
                        # ✨ ENTITY BOOST para imágenes: si el piloto/equipo está en la imagen
                        source = meta.get("source", "").lower()
                        piloto = meta.get("piloto", "").lower()
                        escuderia = meta.get("escuderia", "").lower()
                        
                        # Debug: mostrar qué se recuperó
                        if i < 3:
                            logger.info(f"IMG[{i}] source='{meta.get('source')}' piloto='{meta.get('piloto')}' escuderia='{meta.get('escuderia')}'")
                        
                        if entity_source_hint:
                            entity_lower = entity_source_hint.lower()
                            # Probar coincidencia en SOURCE (filename)
                            if entity_lower in source or source.replace("_", " ") == entity_lower.replace("_", " "):
                                score += 0.8
                                logger.info(f"⚡ Image Boost [+0.8]: {meta.get('source')} matches {entity_source_hint} (source)")
                            # Probar coincidencia en PILOTO
                            if entity_lower in piloto or entity_lower.split("_")[0] in piloto:  # Buscar por nombre o apellido
                                score += 0.6
                                logger.info(f"⚡ Image Boost [+0.6]: Piloto '{meta.get('piloto')}' matches {entity_source_hint}")
                            # Probar coincidencia en ESCUDERÍA
                            if entity_lower in escuderia:
                                score += 0.2
                        
                        imagenes_ranked.append({
                            "path": meta.get("image_path", meta.get("source", "")),
                            "metadata": meta,
                            "score": score
                        })
                    
                    # Ordenar por score descendente y cortar top_k_images
                    imagenes_ranked = sorted(imagenes_ranked, key=lambda x: x['score'], reverse=True)[:top_k_images]
            except Exception as e:
                logger.warning(f"Fallo generando embedding CLIP o consultando imágenes: {e}")
    else:
        logger.info("Omitiendo búsqueda de imágenes (col_images o clip_encoder no disponibles)")

    logger.info(f"RETORNO FINAL → textos: {len(textos_reranked)} | imágenes: {len(imagenes_ranked)}")
    return textos_reranked, imagenes_ranked

# ============================================================================
# GENERACIÓN CON CONTEXTO MULTIMODAL
# ============================================================================
def generar_respuesta_multimodal(
    pregunta: str,
    textos: List[Dict],
    imagenes: List[Dict],
    client_llm
):
    """
    Genera respuesta citando TEXTOS + IMÁGENES.
    """
    
    # Contexto textual (admite lista de dicts {'doc','meta','score'} o tuplas)
    contexto_text = ""
    for i, item in enumerate(textos, 1):
        if isinstance(item, dict):
            doc = item.get('doc', '')
            meta = item.get('meta', {})
        else:
            try:
                doc, meta = item
            except Exception:
                doc, meta = str(item), {}
        fuente = meta.get('source', meta.get('archivo', 'desconocido'))
        contexto_text += f"[DOC {i}] (Fuente: {fuente})\n{doc}\n\n"
    
    # Contexto visual
    contexto_img = ""
    if imagenes:
        contexto_img = "\n### IMÁGENES DE REFERENCIA:\n"
        for i, img in enumerate(imagenes, 1):
            meta = img["metadata"]
            contexto_img += f"[IMG {i}] {meta['source']} - {meta.get('descripcion', meta['tipo'])}\n"
            contexto_img += f"  → {meta.get('escuderia', 'N/A')} | {meta.get('circuito', 'N/A')} | {meta.get('año', 'N/A')}\n"
    
    # System Prompt adaptado
    system_prompt = """# ASISTENTE EXPERTO EN FÓRMULA 1

Eres un analista técnico de F1 que responde basándose en documentos e imágenes.

## COMPORTAMIENTO:
- Responde de forma FLUIDA y NATURAL, sin incluir [DOC X] ni [IMG X] en el texto
- Integra la información de documentos e imágenes de manera orgánica
- Sé preciso con datos técnicos (medidas, reglamentos, récords)
- NO MENCIONES las referencias [DOC X] o [IMG X] en el cuerpo del texto
- Reserva TODAS las referencias para la sección "FUENTES CONSULTADAS"

## FORMATO DE RESPUESTA:
TU RESPUESTA:
[Texto fluido y bien estructurado sin referencias]

FUENTES CONSULTADAS:
- [DOC X]: Descripción breve
- [IMG X]: Descripción breve

## EJEMPLO:
TU RESPUESTA:
El Red Bull RB19 utiliza un fondo plano con efecto venturi agresivo, optimizado para curvas de alta velocidad. Es uno de los sistemas aerodinámicos más avanzados de la parrilla.

FUENTES CONSULTADAS:
- [DOC 1]: Red Bull RB19 especificaciones técnicas
- [IMG 1]: Fotografía del difusor trasero del RB19
"""

    user_prompt = f"""# DOCUMENTOS TÉCNICOS
{contexto_text}
{contexto_img}

# PREGUNTA DEL USUARIO
{pregunta}

# INSTRUCCIONES FINALES:
1. Redacta tu respuesta de forma FLUIDA, sin [DOC] ni [IMG] en el texto principal
2. Al finalizar, añade la sección "FUENTES CONSULTADAS:" con las referencias utilizadas
3. Separa claramente la respuesta de las fuentes"""

    stream = client_llm.chat.completions.create(
        model=MODELO_LLM,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        stream=True,
        temperature=0.3
    )
    
    for chunk in stream:
        content = chunk.choices[0].delta.content
        if content:
            yield content


# ============================================================================
# MAIN
# ============================================================================
def main():
    """
    Interfaz CLI para RAG multimodal. No devuelve nada; solo itera consultas.
    Asegúrate de que recuperar_multimodal esté disponible en el módulo.
    """
    print("\n" + "="*80)
    print("  🏎️  RAG MULTIMODAL F1: Texto + Imágenes")
    print("="*80 + "\n")

    # Verificar base de datos y colecciones
    if not os.path.exists(DB_DIR):
        logger.error("❌ No hay base de datos. Ejecuta primero el pipeline de ingesta (PDFs/Imágenes).")
        return

    client_db = chromadb.PersistentClient(path=DB_DIR)

    # Obtener colecciones (si fallan, poner a None)
    try:
        col_text = client_db.get_collection(COLLECTION_TEXT)
        logger.info(f"✅ Colección textos: {col_text.count()} documentos")
    except Exception:
        logger.error(f"❌ Colección '{COLLECTION_TEXT}' no existe. Ejecuta ingesta de PDFs.")
        return

    try:
        col_images = client_db.get_collection(COLLECTION_IMAGES)
        logger.info(f"✅ Colección imágenes: {col_images.count()} imágenes")
    except Exception:
        logger.warning(f"⚠️ Colección '{COLLECTION_IMAGES}' no existe. Sólo texto disponible.")
        col_images = None

    # Cargar modelos — tolerante a fallos
    model_emb = None
    reranker = None
    clip_encoder = None
    client_llm = None

    try:
        model_emb = SentenceTransformer(MODELO_EMBEDDINGS)
    except Exception as e:
        logger.warning(f"No se pudo cargar model_emb ({MODELO_EMBEDDINGS}): {e}")

    try:
        reranker = CrossEncoder(MODELO_RERANKER)
    except Exception as e:
        logger.warning(f"No se pudo cargar reranker ({MODELO_RERANKER}): {e}")

    try:
        if col_images is not None:
            clip_encoder = um.CLIPImageEncoder(MODELO_VISION)
    except Exception as e:
        logger.warning(f"No se pudo cargar clip_encoder ({MODELO_VISION}): {e}")
        clip_encoder = None

    try:
        client_llm = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    except Exception as e:
        logger.warning(f"No se pudo crear cliente LLM: {e}")
        client_llm = None

    usar_routing = input("🎯 ¿Activar routing por categoría? (s/n): ").lower() == 's'

    # Bucle principal de interacción
    while True:
        print("\n" + "-" * 80)
        pregunta = input("\n🏁 Pregunta sobre F1 (o 'salir'): ")
        if pregunta.strip().lower() in ["salir", "exit"]:
            break

        categoria = None
        if usar_routing and client_llm is not None:
            try:
                categoria = router_f1(pregunta, client_llm)
            except Exception as e:
                logger.warning(f"Router falló: {e}")
                categoria = None

        # Llamada segura a recuperar_multimodal
        try:
            textos, imagenes = recuperar_multimodal(
                pregunta=pregunta,
                col_text=col_text,
                col_images=col_images,
                model_emb=model_emb,
                reranker=reranker,
                clip_encoder=clip_encoder,
                categoria=categoria,
                top_k_text=5,
                top_k_images=3
            )
        except Exception as e:
            logger.error(f"Error en recuperar_multimodal: {e}")
            textos, imagenes = [], []

        if not textos and not imagenes:
            print("❌ No se encontró información relevante.")
            continue

        # Generación usando LLM (streaming si es posible)
        if client_llm is not None:
            print(f"\n💬 Generando respuesta (Categoría: {categoria or 'General'})...\n")
            print("-" * 80)
            try:
                for chunk in generar_respuesta_multimodal(pregunta, textos, imagenes, client_llm):
                    print(chunk, end="", flush=True)
                print("\n" + "-" * 80)
            except Exception as e:
                logger.error(f"Error generando respuesta: {e}")
                # Fallback sencillo: imprimir textos recuperados
                print("\n--- CONTEXTO (fallback) ---")
                for it in textos:
                    print(it.get("meta", {}).get("source", "?"), "-", it.get("doc", "")[:400])
        else:
            # Si no hay LLM, mostrar contexto como fallback
            print("\n⚠️ No hay LLM disponible. Mostrando documentos recuperados:")
            for it in textos:
                print(it.get("meta", {}).get("source", "?"))
                print(it.get("doc", "")[:500])
                print("-" * 40)

        # Listar imágenes encontradas
        if imagenes:
            print("\n📸 IMÁGENES RELEVANTES:")
            for img in imagenes:
                meta = img.get("metadata", {})
                print(f"  • {meta.get('source', meta.get('image_path',''))}")
                print(f"    {meta.get('escuderia','')} | {meta.get('circuito','')} | Score: {img.get('score',0):.3f}")

    logger.info("Sesión finalizada.")

if __name__ == "__main__":
    main()