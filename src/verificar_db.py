"""
Script de Verificación: Estado de ChromaDB y Colecciones
"""

import chromadb
from pathlib import Path
import sys
import os

# Agregar ruta del proyecto
sys.path.insert(0, str(Path(__file__).parent))
import utils

def main():
    print("\n" + "="*70)
    print("  VERIFICADOR DE CHROMADB - RAG IMÁGENES")
    print("="*70 + "\n")
    
    db_dir = str(utils.project_root() / "chroma_db")
    client = chromadb.PersistentClient(path=db_dir)
    
    # 1. Listar colecciones
    print("1️⃣  COLECCIONES DISPONIBLES:")
    collections_list = client.list_collections()
    col_names = [c.name for c in collections_list]
    
    if not col_names:
        print("   ✗ NO hay colecciones")
    else:
        for name in col_names:
            print(f"   ✓ {name}")
    
    # 2. Verificar colección de textos
    print("\n2️⃣  COLECCIÓN TEXTOS (coleccion_f1):")
    try:
        col_text = client.get_collection('coleccion_f1')
        count = col_text.count()
        print(f"   ✓ Existe: {count} documentos")
    except Exception as e:
        print(f"   ✗ NO existe: {e}")
    
    # 3. Verificar colección de imágenes
    print("\n3️⃣  COLECCIÓN IMÁGENES (f1_imagenes):")
    try:
        col_img = client.get_collection('f1_imagenes')
        count = col_img.count()
        print(f"   ✓ Existe: {count} elementos")
        
        if count == 0:
            print("\n   ⚠️  LA COLECCIÓN ESTÁ VACÍA")
            print("   → Necesitas ejecutar: python src/ingesta_imagenes.py")
        else:
            # Verificar estructura de metadatos
            print("\n   📋 VERIFICACIÓN DE METADATOS:")
            samples = col_img.get(limit=3)
            
            for idx, meta in enumerate(samples['metadatas']):
                print(f"\n   Elemento {idx + 1}:")
                
                # Campos críticos
                has_image_path = 'image_path' in meta
                has_source = 'source' in meta
                
                print(f"     • image_path: {'✓ SI' if has_image_path else '✗ NO'}")
                if has_image_path:
                    path = meta['image_path']
                    exists = os.path.exists(path)
                    status = "✓ EXISTE" if exists else "✗ NO EXISTE"
                    print(f"       → {status}")
                    print(f"       → {path[:80]}...")
                
                print(f"     • source: {'✓ SI' if has_source else '✗ NO'}")
                if has_source:
                    print(f"       → {meta['source']}")
                
                print(f"     • tipo: {meta.get('tipo', 'N/A')}")
                print(f"     • escuderia: {meta.get('escuderia', 'N/A')}")
            
            # Estadística final
            print("\n   📊 ESTADÍSTICAS:")
            
            # Contar cuántos tienen image_path
            all_data = col_img.get(limit=col_img.count())
            with_path = sum(1 for m in all_data['metadatas'] if 'image_path' in m)
            path_exists = sum(1 for m in all_data['metadatas'] if m.get('image_path') and os.path.exists(m['image_path']))
            
            print(f"     • Total elementos: {count}")
            print(f"     • Con campo image_path: {with_path}/{count}")
            print(f"     • Rutas que existen: {path_exists}/{with_path}")
            
            if with_path < count:
                print(f"\n   ⚠️  {count - with_path} elementos SIN image_path")
                print(f"      → Re-ejecuta: python src/ingesta_imagenes.py")
            
            if path_exists < with_path:
                print(f"\n   ⚠️  {with_path - path_exists} rutas NO EXISTEN")
                print(f"      → Verifica que los archivos estén en data/imagenes/f1/")
    
    except Exception as e:
        print(f"   ✗ NO existe: {e}")
        print("\n   ⚠️  LA COLECCIÓN NO EXISTE")
        print("   → Necesitas ejecutar: python src/ingesta_imagenes.py")
    
    # 4. Resumen final
    print("\n" + "="*70)
    print("  RESUMEN Y PRÓXIMAS ACCIONES")
    print("="*70)
    
    try:
        col_img = client.get_collection('f1_imagenes')
        if col_img.count() == 0:
            print("\n❌ PROBLEMA ENCONTRADO: Colección de imágenes VACÍA")
            print("\n   SOLUCIÓN:")
            print("   1. Abre terminal en: src/")
            print("   2. Ejecuta: python ingesta_imagenes.py")
            print("   3. Aparecerá ✅ INGESTA COMPLETADA")
    except:
        print("\n❌ PROBLEMA ENCONTRADO: Colección de imágenes NO EXISTE")
        print("\n   SOLUCIÓN: Ejecuta ingesta_imagenes.py")
    
    print("\n")

if __name__ == "__main__":
    main()
