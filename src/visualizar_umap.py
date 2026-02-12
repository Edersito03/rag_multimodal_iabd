"""

UMAP = Uniform Manifold Approximation and Projection


Este script sirve para ver cómo están distribuidos los textos (chunks) dentro del espacio semántico, 
usando ula técnica llamada UMAP que reduce dimensiones (de vectores de 1024 a 2D) para poder visualizarlos en un gráfico.

UMAP te permite:

- Visualizar tu colección de documentos → Ver clusters, temas, outliers
- Debuggear tu sistema → Detectar si documentos similares están cerca
- Explorar la calidad de tus embeddings → Ver si agrupan bien por temas

"""

import umap
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import logging
import os
import chromadb
from dotenv import load_dotenv
from datetime import datetime
import utils

# Configuración básica (si se ejecuta directo)
load_dotenv()
utils.setup_logging()
logger = logging.getLogger("ingesta_hibrida")


def visualizar_umap(collection, n_components=2, color_por="category"):
    """
    Proyecta y visualiza embeddings desde una colección ChromaDB con UMAP.

    Args:
        collection: colección de ChromaDB cargada
        n_components: dimensiones UMAP (2D o 3D)
        color_por: metadato usado para colorear puntos (ej: "category", "source", "subcategory")
    """
    logging.info(f"Aplicando UMAP para visualización (coloreado por '{color_por}')...")

    # Obtener embeddings y metadatos
    # OJO: Sacar TODOS puede ser lento si hay millones. Para demo está bien.
    logger.info("Obteniendo embeddings y metadatos...")
    try:
        results = collection.get(include=["embeddings", "metadatas"])
        embeddings = results["embeddings"]
        metadatas = results["metadatas"]

        logger.info(f"Obtenidos {len(embeddings)} embeddings y {len(metadatas)} metadatos.")

        if len(embeddings) == 0:
            logger.error(f"Error al obtener datos de la colección: {collection}")
            return


    except Exception as e:
        logger.error(f"Error al obtener embeddings y metadatos: {e}")
        return



    # Entrenar modelo UMAP
    # n_neighbors=15, min_dist=0.1 son valores estándar buenos

    # 1. Crear el reductor UMAP
    umap_model = umap.UMAP(
         n_components=2,      # Reducir a 2D para visualizar
         n_neighbors=15,      # Cuántos vecinos considerar (más = más global)
         min_dist=0.1,        # Separación mínima entre puntos (más = más disperso)
         metric='cosine',     # Métrica (cosine es ideal para embeddings de texto)
         random_state=42      # Para reproducibilidad
    )

    #umap_model = umap.UMAP(n_components=n_components, random_state=42)
    
    logging.info(f"Entrenando UMAP con {len(embeddings)} vectores...")
    
    # Proyectar
    # Convertir embeddings a numpy array (UMAP espera arrays) - matriz Numpy 2D
    embedding_matrix = np.array(embeddings)
    if len(embedding_matrix) < 5:
         logging.warning("Muy pocos datos para UMAP (necesitamos al menos 5-10 chunks).")
         return

    projected = umap_model.fit_transform(embedding_matrix)

   
    # Crear DataFrame con metadatos para visualización
    df = pd.DataFrame(projected, columns=["x", "y"][:n_components])
    
    # Extraer la etiqueta de color (si falla, ponemos 'Sin Etiqueta')
    labels = []
    for meta in metadatas:
        val = meta.get(color_por, "Sin Etiqueta")
        # Si es una ruta larga, limpiar solo el nombre del fichero
        if color_por == 'source' and val:
             val = os.path.basename(val)
        labels.append(val)
        
    df[color_por] = labels

    # Gráfico
    plt.figure(figsize=(12, 10))
    sns.scatterplot(
        data=df,
        x="x", y="y",
        hue=color_por,
        style=color_por,
        palette="viridis", # Paleta de colores chula
        s=80, # Tamaño de puntos
        alpha=0.7 # Transparencia
    )
    
    plt.title(f"Mapa Semántico de Chunks (UMAP) - Coloreado por: {color_por}", fontsize=16)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.axis("off") # Quitar ejes feos
    
    # Mostrar primero (bloqueante)
    plt.show() 

    # Guardar figura
    os.makedirs("imagenes", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join("imagenes", f"umap_{color_por}_{timestamp}.png")
    plt.savefig(filename, dpi=300)
    logging.info(f" Gráfico guardado en: {filename}")
    print(f"Gráfico generado: {filename}")
    
    # Abrir el archivo automáticamente (solo Windows)
    try:
        os.startfile(filename)
    except:
        pass

def main():
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    DB_DIR = os.getenv("DB_PATH", os.path.join(CURRENT_DIR, "chroma_db_pdfs"))
    COLLECTION_NAME = "coleccion_pdfs"
    
    if not os.path.exists(DB_DIR):
        print(f"No existe la base de datos en {DB_DIR}. Ejecuta 12_cargar_pdf.py primero.")
        return

    print("Conectando a ChromaDB...")
    client_db = chromadb.PersistentClient(path=DB_DIR)
    collection = client_db.get_collection(name=COLLECTION_NAME)
    
    count = collection.count()
    print(f"Colección cargada con {count} chunks.")
    
    if count == 0:
        return

    # Preguntar por qué columna colorear
    print("\n¿Por qué criterio quieres colorear el mapa?")
    print("1. Por Categoría (category) [Default]")
    print("2. Por Subcategoría (subcategory)")
    print("3. Por Fuente/Archivo (source)")
    
    opc = input("Opción (1-3): ").strip()
    
    campo = "category"
    if opc == '2': campo = "subcategory"
    if opc == '3': campo = "source"
    
    visualizar_umap(collection, color_por=campo)

if __name__ == "__main__":
    main()
