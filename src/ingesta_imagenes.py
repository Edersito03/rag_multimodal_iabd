"""
================================================================================
13_cargar_imagenes.py - INGESTOR HÍBRIDO DE IMÁGENES F1
================================================================================

ANALOGÍA: ARCHIVO FOTOGRÁFICO INTELIGENTE
==========================================
Imagina que trabajas en el archivo histórico de la F1:

1️⃣ RECEPCIÓN:
   - Llegan X fotos: circuitos, coches, podios, telemetría
   
2️⃣ CLASIFICACIÓN HÍBRIDA:
   - MANUAL: Un experto etiqueta las importantes
     → "Red Bull RB19 - Monaco 2023 - Verstappen"
   - IA: Las demás se clasifican automáticamente por nombre/carpeta
   
3️⃣ VECTORIZACIÓN:
   - Cada foto → vector CLIP (512D)
   - Permite buscar con texto: "Ferrari en lluvia"
   
4️⃣ ALMACENAMIENTO:
   - ChromaDB guarda vectores + metadata + referencia a imagen

FLUJO:
======
Imágenes → Validar → Metadata → CLIP Encoding → ChromaDB

================================================================================
"""

import os
import glob
import logging
import shutil
import chromadb
from pathlib import Path
from typing import List, Dict
from dotenv import load_dotenv

import utils
import utils2 as um

# Configuración
ENV_PATH = utils.project_root() / ".env"
load_dotenv(dotenv_path=ENV_PATH)

utils.setup_logging()
logger = logging.getLogger("ingesta_imagenes")

# ============================================================================
# RUTAS
# ============================================================================
DATA_IMG_DIR = utils.data_dir() / "imagenes" / "f1"
logger.info(f"Ruta de imágenes: {DATA_IMG_DIR}")

# Metadata manual (JSON)
ruta_metadata_json = utils.data_dir() / "metadatos_imagenes.json"

# Base de datos
DB_DIR = str(utils.project_root() / "chroma_db")
COLLECTION_IMAGES = os.getenv("COLLECTION_IMAGES", "f1_imagenes")

# Modelo CLIP
MODELO_VISION = os.getenv("MODELO_VISION", "openai/clip-vit-base-patch32")

# ============================================================================
# FUNCIÓN: CARGAR IMÁGENES
# ============================================================================
def cargar_imagenes() -> List[Dict]:
    """
    Carga todas las imágenes y extrae metadata.
    
    Returns:
        Lista de dicts: {ruta, metadata, embedding_pendiente}
    """
    imagenes_info = []
    
    # Buscar todas las imágenes
    patrones = ["*.jpg", "*.jpeg", "*.png"]
    archivos = []
    for patron in patrones:
        archivos.extend(glob.glob(os.path.join(DATA_IMG_DIR, "**", patron), recursive=True))
    
    if not archivos:
        logger.warning(f"No hay imágenes en {DATA_IMG_DIR}")
        return []
    
    logger.info(f"Encontradas {len(archivos)} imágenes. Validando...")
    
    # Validar y extraer metadata
    for ruta_img in archivos:
        # Validar
        if not um.validar_imagen(ruta_img):
            logger.warning(f"Imagen inválida: {os.path.basename(ruta_img)}")
            continue
        
        # Extraer metadata (híbrida: JSON manual > IA)
        metadata = um.extraer_metadata_imagen_f1(ruta_img, str(ruta_metadata_json))
        
        # Añadir ruta absoluta a metadata
        metadata["image_path"] = ruta_img
        metadata["image_size"] = os.path.getsize(ruta_img)
        
        # OCR si es telemetría/gráfico
        if metadata["tipo"] in ["telemetria", "grafico"]:
            texto_ocr = um.extraer_texto_de_imagen(ruta_img)
            if texto_ocr:
                metadata["texto_extraido"] = texto_ocr[:500]  # Primeros 500 chars
        
        imagenes_info.append({
            "ruta": ruta_img,
            "metadata": metadata
        })
        
        logger.info(f"  ✓ {metadata['source']} → {metadata['escuderia']} ({metadata['tipo']})")
    
    return imagenes_info

# ============================================================================
# FUNCIÓN: LIMPIAR METADATA
# ============================================================================
def limpiar_metadata(m):
    limpio = {}
    for k, v in m.items():
        if v is None:
            continue  # o: limpio[k] = "" si prefieres
        if isinstance(v, (str, int, float, bool)):
            limpio[k] = v
        else:
            limpio[k] = str(v)
    return limpio


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("\n" + "="*70)
    print("   INGESTOR DE IMÁGENES F1")
    print("   CLIP Embeddings + Metadata Híbrida")
    print("="*70 + "\n")
    
    # Paso 1: Preparar BD
    if os.path.exists(DB_DIR):
        client_db = chromadb.PersistentClient(path=DB_DIR)
        try:
            client_db.delete_collection(COLLECTION_IMAGES)
            logger.info(f"Colección '{COLLECTION_IMAGES}' borrada")
        except:
            pass
    
    client_db = chromadb.PersistentClient(path=DB_DIR)
    collection = client_db.get_or_create_collection(name=COLLECTION_IMAGES)
    
    # Paso 2: Cargar imágenes
    imagenes_info = cargar_imagenes()
    
    if not imagenes_info:
        logger.error("No hay imágenes válidas. Abortando.")
        return
    
    logger.info(f"{len(imagenes_info)} imágenes listas para vectorizar")
    
    # Paso 3: Cargar modelo CLIP
    logger.info(f"Cargando CLIP: {MODELO_VISION}")
    clip_encoder = um.CLIPImageEncoder(MODELO_VISION)
    
    # Paso 4: Generar embeddings y guardar
    logger.info("Generando embeddings CLIP...")
    
    BATCH_SIZE = 16  # Procesar de a 16 imágenes
    all_ids = []
    all_embeddings = []
    all_metadatas = []
    all_documents = []  # Descripción textual de la imagen
    
    for i in range(0, len(imagenes_info), BATCH_SIZE):
        batch = imagenes_info[i:i+BATCH_SIZE]
        batch_rutas = [img["ruta"] for img in batch]
        
        # Generar embeddings
        batch_embeddings = clip_encoder.encode_images_batch(batch_rutas, batch_size=BATCH_SIZE)
        
        for img_info, embedding in zip(batch, batch_embeddings):
            metadata = img_info["metadata"]
            
            # Crear documento textual (para búsqueda híbrida)
            doc_text = f"{metadata['escuderia']} {metadata['piloto']} {metadata['circuito']} {metadata['tipo']} {metadata.get('descripcion', '')}"
            if "texto_extraido" in metadata:
                doc_text += f" {metadata['texto_extraido']}"
            
            all_documents.append(doc_text.strip())
            all_embeddings.append(embedding.tolist())
            all_metadatas.append(metadata)
            all_ids.append(f"img_{metadata['source'].replace('.', '_')}")
        
        print(f"   Lote {i//BATCH_SIZE + 1}: imágenes {i+1} - {min(i+BATCH_SIZE, len(imagenes_info))}")
    
    # Paso 5: Insertar en ChromaDB
    logger.info("Insertando en ChromaDB...")
    all_metadatas = [limpiar_metadata(m) for m in all_metadatas]
    for i, m in enumerate(all_metadatas):
        for k, v in m.items():
            if v is None:
                print(f"❌ ERROR: metadata None en imagen {i}, campo '{k}'")
                print(m)
                raise SystemExit("Metadatos inválidos detectados")
    collection.add(
        documents=all_documents,
        embeddings=all_embeddings,
        metadatas=all_metadatas,
        ids=all_ids
    )
    
    # Resumen
    print("\n" + "="*70)
    print(f"   ✅ INGESTA COMPLETADA")
    print(f"   {len(imagenes_info)} imágenes indexadas en '{COLLECTION_IMAGES}'")
    print(f"   Base de datos: {DB_DIR}")
    print("="*70)
    
    # Estadísticas
    escuderias = {}
    tipos = {}
    for img in imagenes_info:
        esc = img["metadata"]["escuderia"]
        tipo = img["metadata"]["tipo"]
        escuderias[esc] = escuderias.get(esc, 0) + 1
        tipos[tipo] = tipos.get(tipo, 0) + 1
    
    print("\n📊 ESTADÍSTICAS:")
    print(f"  Escuderías: {dict(sorted(escuderias.items(), key=lambda x: x[1], reverse=True))}")
    print(f"  Tipos: {dict(sorted(tipos.items(), key=lambda x: x[1], reverse=True))}")
    
    print("\n🎯 PRÓXIMOS PASOS:")
    print("  1. Ejecuta la rag multimodal para búsqueda híbrida")
    print("  2. Prueba búsquedas como: 'Red Bull en lluvia' o 'circuito Monaco'")
    print("-"*70 + "\n")


if __name__ == "__main__":
    main()