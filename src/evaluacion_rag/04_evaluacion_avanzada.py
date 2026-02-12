"""
================================================================================
04_evaluacion_avanzada.py - MÉTRICAS AVANZADAS PARA RAG de FÓRMULA 1
================================================================================

OBJETIVO:
    Ir más allá del pipeline básico (Hit Rate, MRR, RAGAS) e identificar problemas
    específicos de tu RAG de F1. Estas métricas detectan:
    
    1. LATENCIA: ¿Es rápido? (Requisito crítico para producción)
    2. COBERTURA POR CATEGORÍA: ¿Funciona igual para pilotos, circuitos, etc?
    3. ERRORES COMUNES: ¿Qué preguntas de F1 fallan frecuentemente?
    4. DIVERSIDAD DE FUENTES: ¿Usa múltiples documentos o siempre los mismos?
    5. CONSISTENCIA: ¿Responde igual a la misma pregunta dos veces?
    6. CONFIANZA: ¿El sistema sabe cuándo NO sabe?

================================================================================
¿QUÉ SON ESTAS MÉTRICAS?
================================================================================

📊 LATENCIA (Response Time)
   Mide cuénto tarda el RAG en responder.
   Bueno: < 2-3 segundos
   Aceptable: 3-5 segundos
   Malo: > 5 segundos


📊 COBERTURA POR CATEGORÍA
   Si preguntas sobre Different categories, ¿responde igual de bien?
   
   Categorías de tu RAG F1:
   - Circuitos: "¿Cuáles son las características de Silverstone?"
   - Pilotos: "¿Cuál es la nacionalidad de Lewis Hamilton?"
   - Escuderías: "¿Cuántos títulos tiene Mercedes?"
   - Temporadas: "¿Quién ganó el campeonato en 2023?"
   
   Si Hit Rate es: Circuitos=80%, Pilotos=60%, Escuderías=50%
   → Problema: El RAG es sesgado hacia circuitos


📊 ANÁLISIS DE ERRORES
   Cuando el RAG falla, ¿por qué falló?
   
   Tipos de errores:
   - RETRIEVAL_FAIL: No encontró el documento correcto
   - GENERATION_FAIL: Encontró el doc pero no respondió bien
   - CONTEXT_CONFUSION: Mezcló información de múltiples docs
   - HALLUCINATION: Se inventó datos


📊 DIVERSIDAD DE FUENTES
   ¿El RAG siempre trae los mismos 3 documentos?
   
   Ideal: Para 10 preguntas, usa > 15 documentos únicos
   Malo: Para 10 preguntas, usa siempre los mismos 5 docs


📊 CONSISTENCIA
   Si preguntas lo mismo dos veces, ¿da la misma respuesta?
   
   Métrica: Similarity entre respuesta_1 y respuesta_2
   Bueno: > 0.85 (muy similar)
   Malo: < 0.6 (respuestas diferentes)


📊 CONFIANZA
   ¿El RAG dice "No tengo información" cuando no debe inventar?
   
   Una RAG honesta dice "No sé" en lugar de alucinar.
   
   Métrica: % de respuestas que empieza con "No tengo información"
   Ideal: 5-10% (responde a la mayoría pero reconoce límites)
   Alto: > 20% (demasiado conservador)
   Bajo: < 2% (probablemente alucinando)


================================================================================
USO:
    cd src/evaluacion_rag
    python 04_evaluacion_avanzada.py
================================================================================
"""

import os
import sys
import json
import time
import logging
import chromadb
from collections import defaultdict
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np
from pathlib import Path
from tqdm import tqdm
import csv

# Añadir la carpeta padre (src/) al path para encontrar utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils

# Configuración - Cargar .env desde la raíz del proyecto
ENV_PATH = utils.project_root() / ".env"
load_dotenv(dotenv_path=ENV_PATH)
utils.setup_logging()
logger = logging.getLogger("eval_avanzada")

# RUTAS
DB_DIR = str(utils.project_root() / "chroma_db")
COLLECTION_NAME = "coleccion_f1"  # Colección correcta en ChromaDB
GOLDEN_SET_PATH = str(utils.project_root() / "src" / "evaluacion_rag" / "golden_set_manual.jsonl")

# CONFIGURACION DEL LLM
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
MODELO_LLM = os.getenv("MODELO_LLM", "deepseek-r1:8b")

MODELO_EMBEDDINGS = os.getenv("MODELO_EMBEDDINGS", "all-MiniLM-L6-v2")  # 384-dim, mismo que ChromaDB
MODELO_RERANKER = os.getenv("MODELO_RERANKER", "BAAI/bge-reranker-v2-m3")

# ============================================================================
# 1. SETUP
# ============================================================================
def iniciar_sistema():
    logger.info("  Iniciando sistema de evaluación avanzada...")
    
    if not os.path.exists(DB_DIR):
        logger.error("No hay base de datos Chroma.")
        return None, None, None, None
    
    client_db = chromadb.PersistentClient(path=DB_DIR)
    col = client_db.get_collection(COLLECTION_NAME)
    
    model_emb = SentenceTransformer(MODELO_EMBEDDINGS)
    reranker = CrossEncoder(MODELO_RERANKER)
    client_llm = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    
    return col, model_emb, reranker, client_llm

# ============================================================================
# 2. FUNCIONES RAG
# ============================================================================
def generar_respuesta_rag_con_tiempos(pregunta, col, model_emb, reranker, client_llm):
    """Genera respuesta y registra todos los tiempos."""
    
    tiempos = {}
    retrieved_ids = []
    
    # RETRIEVE
    inicio = time.time()
    q_emb = utils.generar_embeddings(model_emb, [pregunta])
    res = col.query(query_embeddings=q_emb, n_results=10)
    docs = res['documents'][0]
    retrieved_ids = res['ids'][0] if res['ids'] else []
    tiempos['retrieve'] = time.time() - inicio
    
    if not docs: 
        return "", [], 0, tiempos
    
    # RERANK
    inicio = time.time()
    pares = [[pregunta, doc] for doc in docs]
    scores = reranker.predict(pares)
    top_3 = [doc for score, doc in sorted(zip(scores, docs), reverse=True)[:3]]
    tiempos['rerank'] = time.time() - inicio
    
    # GENERATE
    inicio = time.time()
    contexto_str = "\n---\n".join(top_3)
    prompt = f"""Eres un experto en Fórmula 1. Responde SOLO con información del contexto.

CONTEXTO:
{contexto_str}

PREGUNTA: {pregunta}

INSTRUCCIONES:
- Si la respuesta está en el contexto, responde de forma clara y directa.
- Si NO encuentras la respuesta en el contexto, di exactamente: "No tengo información sobre eso."
- NO inventes información que no esté en el contexto.

RESPUESTA:"""
    
    resp = client_llm.chat.completions.create(
        model=MODELO_LLM,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    tiempos['generate'] = time.time() - inicio
    
    respuesta = resp.choices[0].message.content
    tiempos['total'] = sum(tiempos.values())
    
    return respuesta, retrieved_ids, len(set(retrieved_ids)), tiempos

# ============================================================================
# 3. MÉTRICAS AVANZADAS
# ============================================================================

def evaluar_latencia(casos_test, col, model_emb, reranker, client_llm):
    """Mide cuánto tarda el RAG en responder."""
    logger.info("\n[1] Evaluando LATENCIA...")
    
    tiempos_por_etapa = {"retrieve": [], "rerank": [], "generate": [], "total": []}
    tiempos_por_pregunta = []
    
    for caso in tqdm(casos_test[:10], desc="Latencia", unit="pregunta"):  # Top 10 para no tardar
        pregunta = caso['query']
        _, _, _, tiempos = generar_respuesta_rag_con_tiempos(
            pregunta, col, model_emb, reranker, client_llm
        )
        
        for etapa, tiempo in tiempos.items():
            tiempos_por_etapa[etapa].append(tiempo)
        
        tiempos_por_pregunta.append({
            "pregunta": pregunta[:50],
            "tiempo_total": tiempos['total']
        })
    
    # Estadísticas
    stats = {}
    for etapa, tiempos_list in tiempos_por_etapa.items():
        stats[etapa] = {
            "min": np.min(tiempos_list),
            "max": np.max(tiempos_list),
            "media": np.mean(tiempos_list),
            "std": np.std(tiempos_list)
        }
    
    return stats, tiempos_por_pregunta

def evaluar_cobertura_por_categoria(casos_test, col, model_emb, reranker):
    """Mide el Hit Rate por categoría de F1."""
    logger.info("\n[2] Evaluando COBERTURA POR CATEGORÍA...")
    
    # Mapear casos a categorías
    casos_por_cat = defaultdict(list)
    
    for caso in casos_test:
        meta = caso.get('metadata', {})
        cat = meta.get('category', 'desconocida')
        casos_por_cat[cat].append(caso)
    
    resultados = {}
    
    for categoria, casos in casos_por_cat.items():
        if not casos:
            continue
        
        aciertos = 0
        for caso in casos:
            pregunta = caso['query']
            target_ids = caso.get('relevant_ids', [])
            
            q_emb = utils.generar_embeddings(model_emb, [pregunta])
            res = col.query(query_embeddings=q_emb, n_results=3)
            recuperados_ids = res['ids'][0] if res['ids'] else []
            
            if any(tid in recuperados_ids for tid in target_ids):
                aciertos += 1
        
        hit_rate = aciertos / len(casos) if casos else 0
        resultados[categoria] = {
            "total_preguntas": len(casos),
            "aciertos": aciertos,
            "hit_rate": hit_rate * 100
        }
    
    return resultados

def evaluar_diversidad_de_fuentes(casos_test, col, model_emb):
    """Mide cuántos documentos únicos usa el RAG."""
    logger.info("\n[3] Evaluando DIVERSIDAD DE FUENTES...")
    
    documentos_usados = set()
    contador_queries = 0
    
    for caso in tqdm(casos_test, desc="Diversidad", unit="pregunta"):
        pregunta = caso['query']
        
        q_emb = utils.generar_embeddings(model_emb, [pregunta])
        res = col.query(query_embeddings=q_emb, n_results=5)
        
        for doc_id in res['ids'][0]:
            documentos_usados.add(doc_id)
        
        contador_queries += 1
    
    diversidad_ratio = len(documentos_usados) / contador_queries
    
    return {
        "documentos_unicos": len(documentos_usados),
        "total_queries": contador_queries,
        "ratio_diversidad": diversidad_ratio,
        "evaluacion": "BUENA" if diversidad_ratio > 1.5 else "BAJA"
    }

def evaluar_consistencia(casos_test, col, model_emb, reranker, client_llm):
    """¿Responde igual a la misma pregunta dos veces?"""
    logger.info("\n[4] Evaluando CONSISTENCIA...")
    
    similarities = []
    
    for caso in tqdm(casos_test[:5], desc="Consistencia", unit="pregunta"):  # Top 5
        pregunta = caso['query']
        
        # Primera respuesta
        resp1, _, _, _ = generar_respuesta_rag_con_tiempos(
            pregunta, col, model_emb, reranker, client_llm
        )
        
        # Segunda respuesta
        resp2, _, _, _ = generar_respuesta_rag_con_tiempos(
            pregunta, col, model_emb, reranker, client_llm
        )
        
        # Comparar
        if resp1 and resp2:
            emb1 = model_emb.encode(resp1)
            emb2 = model_emb.encode(resp2)
            similarity = util.pytorch_cos_sim(emb1, emb2).item()
            similarities.append(similarity)
    
    media_similarity = np.mean(similarities) if similarities else 0
    
    return {
        "media_similaridad": media_similarity,
        "evaluacion": "EXCELENTE" if media_similarity > 0.85 else "BUENA" if media_similarity > 0.7 else "MALA"
    }

def evaluar_confianza(casos_test, col, model_emb, reranker, client_llm):
    """¿El RAG admite cuando no sabe algo?"""
    logger.info("\n[5] Evaluando CONFIANZA (No tengo información)...")
    
    respuestas_desconocidas = 0
    
    for caso in tqdm(casos_test, desc="Confianza", unit="pregunta"):
        pregunta = caso['query']
        
        respuesta, _, _, _ = generar_respuesta_rag_con_tiempos(
            pregunta, col, model_emb, reranker, client_llm
        )
        
        if "No tengo información" in respuesta or "no sé" in respuesta.lower():
            respuestas_desconocidas += 1
    
    porcentaje = (respuestas_desconocidas / len(casos_test)) * 100 if casos_test else 0
    
    return {
        "respuestas_desconocidas": respuestas_desconocidas,
        "total_preguntas": len(casos_test),
        "porcentaje": porcentaje,
        "evaluacion": "IDEAL" if 5 <= porcentaje <= 15 else "CONSERVADOR" if porcentaje > 20 else "MUY OPTIMISTA"
    }

def analizar_errores(casos_test, col, model_emb, reranker, client_llm):
    """Clasifica los tipos de errores que comete el RAG."""
    logger.info("\n[6] Analizando TIPOS DE ERRORES...")
    
    errores = defaultdict(int)
    detalles_errores = []
    
    for caso in tqdm(casos_test, desc="Errores", unit="pregunta"):
        pregunta = caso['query']
        ground_truth = caso.get('ground_truth', '')
        target_ids = caso.get('relevant_ids', [])
        
        # Generar respuesta
        respuesta, retrieved_ids, _, _ = generar_respuesta_rag_con_tiempos(
            pregunta, col, model_emb, reranker, client_llm
        )
        
        # Clasificar error
        documento_encontrado = any(tid in retrieved_ids for tid in target_ids)
        respuesta_coherente = "No tengo información" not in respuesta and len(respuesta) > 10
        
        if not documento_encontrado:
            errores['RETRIEVAL_FAIL'] += 1
            tipo_error = 'RETRIEVAL_FAIL'
        elif not respuesta_coherente:
            errores['GENERATION_FAIL'] += 1
            tipo_error = 'GENERATION_FAIL'
        else:
            respuesta_correcta = ground_truth.lower() in respuesta.lower() or respuesta.lower() in ground_truth.lower()
            if not respuesta_correcta:
                errores['RESPUESTA_INEXACTA'] += 1
                tipo_error = 'RESPUESTA_INEXACTA'
            else:
                continue  # Sin error
        
        detalles_errores.append({
            "pregunta": pregunta[:60],
            "tipo_error": tipo_error,
            "respuesta": respuesta[:100]
        })
    
    return dict(errores), detalles_errores[:10]  # Top 10 errores

# ============================================================================
# MAIN
# ============================================================================
def main():
    logger.info("="*80)
    logger.info(" EVALUACIÓN AVANZADA DE RAG - Fórmula 1")
    logger.info("="*80)

    col, model_emb, reranker, client_llm = iniciar_sistema()
    if not col: return

    # Cargar Golden Set
    if not os.path.exists(GOLDEN_SET_PATH):
        logger.error(f"Falta el Golden Set: {GOLDEN_SET_PATH}")
        return
    
    logger.info("Cargando Golden Set...")
    casos_test = []
    with open(GOLDEN_SET_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            casos_test.append(json.loads(line))
    
    if not casos_test:
        logger.error("Golden Set vacío")
        return
    
    logger.info(f"Evaluando {len(casos_test)} casos de prueba...\n")

    # ========================================================================
    # EJECUTAR TODAS LAS EVAL
    # ========================================================================
    
    resultados_completos = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_casos": len(casos_test)
    }
    
    # 1. Latencia
    stats_latencia, tiempos_preguntas = evaluar_latencia(casos_test, col, model_emb, reranker, client_llm)
    resultados_completos['latencia'] = stats_latencia
    
    # 2. Cobertura por categoría
    cobertura = evaluar_cobertura_por_categoria(casos_test, col, model_emb, reranker)
    resultados_completos['cobertura_por_categoria'] = cobertura
    
    # 3. Diversidad
    diversidad = evaluar_diversidad_de_fuentes(casos_test, col, model_emb)
    resultados_completos['diversidad'] = diversidad
    
    # 4. Consistencia
    consistencia = evaluar_consistencia(casos_test, col, model_emb, reranker, client_llm)
    resultados_completos['consistencia'] = consistencia
    
    # 5. Confianza
    confianza = evaluar_confianza(casos_test, col, model_emb, reranker, client_llm)
    resultados_completos['confianza'] = confianza
    
    # 6. Errores
    errores, detalles = analizar_errores(casos_test, col, model_emb, reranker, client_llm)
    resultados_completos['errores'] = errores
    resultados_completos['detalles_errores'] = detalles

    # ========================================================================
    # REPORTE VISUAL
    # ========================================================================
    print("\n" + "="*80)
    print(" REPORTE DE EVALUACIÓN AVANZADA - RAG de Fórmula 1")
    print("="*80)

    print("\n📊 [1] LATENCIA (Response Time)")
    print("-"*80)
    for etapa, stats in stats_latencia.items():
        print(f"  {etapa.upper():10s} → Media: {stats['media']:.2f}s  |  Min: {stats['min']:.2f}s  |  Max: {stats['max']:.2f}s")

    print("\n📊 [2] COBERTURA POR CATEGORÍA (Hit Rate %)")
    print("-"*80)
    for categoria, datos in cobertura.items():
        print(f"  {categoria:15s} → Hit Rate: {datos['hit_rate']:.1f}%  ({datos['aciertos']}/{datos['total_preguntas']})")

    print("\n📊 [3] DIVERSIDAD DE FUENTES")
    print("-"*80)
    div = resultados_completos['diversidad']
    print(f"  Documentos únicos: {div['documentos_unicos']}")
    print(f"  Ratio diversidad: {div['ratio_diversidad']:.2f}  (Ideal > 1.5)")
    print(f"  Evaluación: {div['evaluacion']}")

    print("\n📊 [4] CONSISTENCIA")
    print("-"*80)
    cons = resultados_completos['consistencia']
    print(f"  Similaridad media: {cons['media_similaridad']:.3f}  (0=diferente, 1=igual)")
    print(f"  Evaluación: {cons['evaluacion']}")

    print("\n📊 [5] CONFIANZA (Admitir limitaciones)")
    print("-"*80)
    conf = resultados_completos['confianza']
    print(f"  % respuestas 'No sé': {conf['porcentaje']:.1f}%")
    print(f"  Evaluación: {conf['evaluacion']}")
    print(f"  Ideal: 5-15% (demasiado bajo = alucinación, demasiado alto = conservador)")

    print("\n📊 [6] ANÁLISIS DE ERRORES")
    print("-"*80)
    print("  Tipos de errores encontrados:")
    for tipo, cantidad in errores.items():
        porcentaje = (cantidad / len(casos_test)) * 100
        print(f"    - {tipo:20s}: {cantidad:3d}  ({porcentaje:.1f}%)")
    
    if detalles:
        print("\n  Ejemplos de errores:")
        for detalle in detalles[:5]:
            print(f"    Q: {detalle['pregunta']}")
            print(f"    Error: {detalle['tipo_error']}")
            print()

    print("\n" + "="*80)

    # ========================================================================
    # GUARDAR REPORTE JSON Y CSV
    # ========================================================================
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # JSON
    json_filename = f"reporte_avanzado_{timestamp}.json"
    json_path = utils.project_root() / "src" / json_filename
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(resultados_completos, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Reporte JSON guardado: {json_filename}")
    
    # CSV de tiempos
    csv_tiempos = f"tiempos_respuesta_{timestamp}.csv"
    csv_path = utils.project_root() / "src" / csv_tiempos
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["pregunta", "tiempo_total"])
        writer.writeheader()
        writer.writerows(tiempos_preguntas)
    print(f"✅ Tiempos guardados: {csv_tiempos}")

if __name__ == "__main__":
    main()
