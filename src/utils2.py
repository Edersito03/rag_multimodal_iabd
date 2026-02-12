"""
utils_multimodal.py - UTILIDADES PARA RAG MULTIMODAL (TEXTO + IMÁGENES)
================================================================================

FUNCIONALIDADES:
1. Embeddings de imágenes con CLIP (normalizado)
2. Extracción de metadata de imágenes F1 desde JSON
3. OCR para imágenes con texto
4. Procesamiento híbrido texto-imagen

CLIP: Une texto e imagen en el MISMO espacio vectorial normalizado
"""

import os
import logging
import re
from pathlib import Path
from typing import List, Dict, Optional
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
import numpy as np
import json

logger = logging.getLogger("utils_multimodal")

# ============================================================================
# CLASE ÚNICA: PROCESADOR CLIP (IMAGEN + TEXTO)
# ============================================================================
class CLIPImageEncoder:
    """
    Codificador multimodal CLIP: imagen ↔ texto en espacio 512D normalizado.
    Ambos SIEMPRE salen normalizados para consistencia.
    """
    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        logger.info(f"Cargando modelo CLIP: {model_name}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        logger.info(f"✅ CLIP cargado en {self.device} (normalización: L2)")

    def _get_embedding_from_output(self, out):
        """
        Extrae embedding tensor de distintas formas de salida CLIP.
        """
        if isinstance(out, torch.Tensor):
            return out
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, "image_embeds"):
            return out.image_embeds
        if hasattr(out, "text_embeds"):
            return out.text_embeds
        raise ValueError(f"No se pudo extraer embedding de {type(out)}")

    def _normalize_embedding(self, emb: np.ndarray) -> np.ndarray:
        """
        Normaliza un embedding a norma L2 = 1.
        CRÍTICO: ChromaDB calcula distancias coseno correctas solo con vectores normalizados.
        """
        norm = np.linalg.norm(emb, ord=2)
        if norm > 0 and not np.isnan(norm):
            return (emb / norm).astype(np.float32)
        return emb.astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        """
        Texto → vector 512D normalizado.
        Idéntico espacio que imágenes para búsqueda híbrida.
        """
        try:
            inputs = self.processor(
                text=[text], 
                return_tensors="pt", 
                padding=True, 
                truncation=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                out = self.model.get_text_features(**inputs)
            
            tensor = self._get_embedding_from_output(out)  # [1, 512]
            arr = tensor[0].detach().cpu().numpy()  # [512]
            return self._normalize_embedding(arr)
            
        except Exception as e:
            logger.error(f"❌ Error codificando texto: {e}")
            return np.zeros(512, dtype=np.float32)

    def encode_image(self, image_path: str) -> np.ndarray:
        """
        Una imagen → vector 512D normalizado.
        """
        try:
            img = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=[img], return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                out = self.model.get_image_features(**inputs)
            
            tensor = self._get_embedding_from_output(out)  # [1, 512]
            arr = tensor[0].detach().cpu().numpy()  # [512]
            return self._normalize_embedding(arr)
            
        except Exception as e:
            logger.error(f"❌ Error procesando {os.path.basename(image_path)}: {e}")
            return np.zeros(512, dtype=np.float32)

    def encode_images_batch(self, image_paths: List[str], batch_size: int = 32) -> List[np.ndarray]:
        """
        Múltiples imágenes (batch) → vectores 512D normalizados.
        """
        embeddings = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = []
            
            for path in batch_paths:
                try:
                    batch_images.append(Image.open(path).convert("RGB"))
                except Exception as e:
                    logger.warning(f"⚠️ Error abriendo {os.path.basename(path)}: {e}")
                    batch_images.append(Image.new("RGB", (224, 224)))
            
            # Process batch
            inputs = self.processor(images=batch_images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                out = self.model.get_image_features(**inputs)
            
            tensor = self._get_embedding_from_output(out)  # [batch_size, 512]
            batch_embs = tensor.detach().cpu().numpy()
            
            # Normalizar cada uno
            for emb in batch_embs:
                embeddings.append(self._normalize_embedding(emb))
        
        return embeddings


# ============================================================================
# EXTRACCIÓN DE METADATA: JSON PRIMERO, INFERENCIA COMO RESPALDO
# ============================================================================
def extraer_metadata_imagen_f1(
    ruta_imagen: str, 
    metadata_json: Optional[str] = None
) -> Dict:
    """
    Extrae metadata de imagen F1 con ESTRATEGIA HÍBRIDA:
    
    1️⃣ PRIMERO: Intenta leer desde JSON (metadata manual precisa)
    2️⃣ RESPALDO: Infiere del nombre/carpeta (IA básica)
    
    Retorna Dict con campos:
        - source: nombre archivo (ej: "charles_leclerc.jpg")
        - escuderia: nombre equipo o "Unknown"
        - piloto: nombre piloto o "Unknown"
        - circuito: nombre circuito o "Unknown"
        - año: int o None
        - tipo: "piloto"|"escuderia"|"circuito"|"coche"|"general"
        - descripcion: texto descriptivo
    """
    
    nombre_archivo = os.path.basename(ruta_imagen)
    
    # CASO A: Buscar en JSON si existe
    if metadata_json and os.path.exists(metadata_json):
        try:
            with open(metadata_json, 'r', encoding='utf-8') as f:
                manual_data = json.load(f)
            
            if nombre_archivo in manual_data:
                meta = manual_data[nombre_archivo].copy()
                # Asegurar campos obligatorios
                meta.setdefault("source", nombre_archivo)
                meta.setdefault("tipo", "general")
                meta.setdefault("escuderia", "Unknown")
                meta.setdefault("piloto", "Unknown")
                meta.setdefault("circuito", "Unknown")
                meta.setdefault("descripcion", "")
                meta.setdefault("año", None)
                
                logger.debug(f"📋 Meta JSON: {nombre_archivo} → {meta.get('piloto', '')}")
                return meta
                
        except Exception as e:
            logger.warning(f"⚠️ Error leyendo JSON metadata: {e}")
    
    # CASO B: Inferir del nombre/carpeta (fallback)
    logger.debug(f"🤖 Infiriendo metadata de: {nombre_archivo}")
    
    nombre_lower = nombre_archivo.lower().replace("_", " ").replace(".jpg", "").replace(".png", "")
    carpeta = os.path.basename(os.path.dirname(ruta_imagen)).lower()
    
    metadata = {
        "source": nombre_archivo,
        "escuderia": "Unknown",
        "piloto": "Unknown",
        "circuito": "Unknown",
        "año": None,
        "tipo": "general",
        "descripcion": nombre_lower.title()
    }
    
    # Detectar tipo por carpeta
    if "piloto" in carpeta:
        metadata["tipo"] = "piloto"
        metadata["piloto"] = nombre_lower.title()
    elif "escuderia" in carpeta:
        metadata["tipo"] = "escuderia"
        metadata["escuderia"] = nombre_lower.title()
    elif "circuito" in carpeta:
        metadata["tipo"] = "circuito"
        metadata["circuito"] = nombre_lower.title()
    elif "coches" in carpeta or "coche" in carpeta:
        metadata["tipo"] = "coche"
    
    # Buscar año (2020-2099)
    año_match = re.search(r'\b(20\d{2})\b', nombre_archivo)
    if año_match:
        metadata["año"] = int(año_match.group(1))
    
    # Escuderías comunes en nombre
    escuderias_keywords = {
        "ferrari": "Ferrari",
        "mercedes": "Mercedes",
        "redbull": "Red Bull Racing",
        "mclaren": "McLaren",
        "williams": "Williams",
        "alpine": "Alpine",
        "aston": "Aston Martin",
        "haas": "Haas",
        "sauber": "Sauber",
        "lotus": "Lotus",
        "alfa": "Alfa Romeo",
    }
    for keyword, equipo in escuderias_keywords.items():
        if keyword in nombre_lower:
            metadata["escuderia"] = equipo
            break
    
    return metadata


# ============================================================================
# VALIDACIÓN Y PREPROCESAMIENTO
# ============================================================================
def validar_imagen(ruta_imagen: str, max_size_mb: float = 10.0) -> bool:
    """
    Verifica que una imagen sea válida para CLIP.
    """
    if not os.path.exists(ruta_imagen):
        return False
    
    ext = os.path.splitext(ruta_imagen)[1].lower()
    if ext not in ['.jpg', '.jpeg', '.png']:
        return False
    
    size_mb = os.path.getsize(ruta_imagen) / (1024 * 1024)
    if size_mb > max_size_mb:
        logger.warning(f"⚠️ Imagen muy grande: {size_mb:.1f}MB")
        return False
    
    try:
        img = Image.open(ruta_imagen)
        img.verify()
        return True
    except:
        return False


def extraer_texto_de_imagen(ruta_imagen: str) -> str:
    """
    Extrae texto de imágenes (telemetría, gráficos).
    Requiere: pytesseract y tesseract-ocr instalados.
    """
    try:
        import pytesseract
        image = Image.open(ruta_imagen)
        texto = pytesseract.image_to_string(image, lang='eng+spa')
        return texto.strip()
    except ImportError:
        logger.warning("⚠️ OCR no disponible (instala: pip install pytesseract)")
        return ""
    except Exception as e:
        logger.debug(f"OCR error: {e}")
        return ""
