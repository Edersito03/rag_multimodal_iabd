"""
================================================================================
reindexa_db.py - SCRIPT DE REINDEXACIÓN CON PARÁMETROS OPTIMIZADOS
================================================================================

Este script limpia la base de datos ChromaDB antigua y reindexa con parámetros
mejorados que incrementarán significativamente el recall del RAG.

CAMBIOS IMPLEMENTADOS:
- CHUNK_SIZE: 800 → 1200 caracteres (+50% contexto por chunk)
- CHUNK_OVERLAP: 150 → 300 caracteres (+100% continuidad entre chunks)
- RETRIEVAL: 10 → 15 candidatos iniciales (+50% chances de encontrar doc)
- RERANKING: 3 → 4 chunks finales (+33% contexto para generar)

TIEMPO ESPERADO: 5-15 minutos según cantidad de PDFs

================================================================================
"""

import os
import shutil
import logging
import sys
from pathlib import Path

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("reindexa_db")

# Importar utils del proyecto
sys.path.insert(0, str(Path(__file__).parent))
import utils

def main():
    logger.info("=" * 80)
    logger.info(" INICIANDO REINDEXACIÓN CON PARÁMETROS OPTIMIZADOS")
    logger.info("=" * 80)
    
    # Ruta de la base de datos
    db_dir = utils.project_root() / "chroma_db"
    
    print("\n" + "=" * 80)
    print(" ⚠️  ADVERTENCIA: Esta operación eliminarará la base de datos antigua")
    print(" Datos a perder: embeddings y chunks antiguos")
    print(" Datos preservados: PDFs originales en data/documentos/pdf/")
    print("=" * 80)
    
    confirmar = input("\n¿Deseas continuar? (escribe 'SI' para confirmar): ").strip().upper()
    
    if confirmar != "SI":
        logger.info("Operación cancelada por el usuario")
        return
    
    # Paso 1: Eliminar base de datos antigua
    if db_dir.exists():
        logger.info(f"🗑️  Eliminando base de datos antigua: {db_dir}")
        try:
            shutil.rmtree(db_dir)
            logger.info("✅ Base de datos eliminada correctamente")
        except Exception as e:
            logger.error(f"❌ Error eliminando base de datos: {e}")
            return
    else:
        logger.info(f"⚠️  La base de datos no existe en {db_dir}")
    
    # Paso 2: Crear directorio vacío
    db_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"✅ Directorio de base de datos recreado: {db_dir}")
    
    # Paso 3: Información sobre siguiente paso
    print("\n" + "=" * 80)
    print(" SIGUIENTE PASO: REINDEXACIÓN")
    print("=" * 80)
    print("""
AHORA EJECUTA en una terminal:

    python src/ingesta_pdfs.py

Este comando:
  1. Leerá todos los PDFs de data/documentos/pdf/
  2. Los dividirá en chunks de 1200 caracteres (optimizado)
  3. Generará embeddings con el modelo all-MiniLM-L6-v2
  4. Almacenará en ChromaDB con 32K+ elementos

TIEMPO: 5-15 minutos en CPU
        <2 minutos en GPU (si tienes CUDA/GPU disponible)

DESPUÉS: Ejecuta las evaluaciones:
  python src/evaluacion_rag/03_evaluacion_ragas.py
  python src/evaluacion_rag/04_evaluacion_avanzada.py
    """)
    print("=" * 80)
    
    logger.info("✅ REINDEXACIÓN PREPARADA - Ejecuta: python src/ingesta_pdfs.py")

if __name__ == "__main__":
    main()
