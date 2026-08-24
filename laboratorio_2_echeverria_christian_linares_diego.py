"""
CC3103 - Procesamiento de Lenguaje Natural
Laboratorio 2: Motor de Busqueda Semantica
Estudiantes: Christian Echeverria, Diego Linares

Instalacion:
    pip install sentence-transformers numpy scikit-learn

Ejecucion:
    python laboratorio_2_echeverria_christian_linares_diego.py
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np


MODELO_EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# El corpus pertenece al dominio de soporte tecnico.
CORPUS = [
    "No puedo iniciar sesion en mi cuenta.",
    "Olvide mi clave de acceso al sistema.",
    "El usuario desea cambiar su contrasena.",
    "La cuenta fue bloqueada por demasiados intentos fallidos.",
    "Es posible recuperar el acceso usando las credenciales registradas.",
    "La plataforma muestra un error durante la autenticacion.",
    "El cliente quiere actualizar el correo electronico de su perfil.",
    "El codigo de verificacion no llega al correo registrado.",
    "La aplicacion movil no abre en el telefono.",
    "El programa deja de responder despues de unos minutos.",
    "Cerrar y volver a abrir la aplicacion puede resolver el fallo.",
    "La computadora no tiene conexion a internet.",
    "La red wifi se desconecta constantemente.",
    "Reiniciar el router puede restablecer la conexion.",
    "La computadora portatil no detecta ninguna red inalambrica.",
    "Necesito instalar una impresora nueva en la computadora.",
    "La impresora no imprime aunque aparece conectada.",
    "El sistema operativo necesita instalar una actualizacion.",
    "El disco duro no tiene espacio disponible.",
    "Se recomienda crear una copia de seguridad de los archivos.",
    "El antivirus detecto una posible amenaza en el equipo.",
    "El microfono no funciona durante las videollamadas.",
    "Los altavoces de la computadora no reproducen sonido.",
    "La pantalla queda negra despues de encender el equipo.",
]


CONSULTAS = [
    # Coincidencia directa de palabras.
    "quiero cambiar mi contrasena",
    # Relacion semantica sin usar los terminos principales del documento.
    "se me olvido la llave para entrar a mi perfil",
    # Parafrasis en la que keyword search puede fallar.
    "el programa se queda congelado",
    # Consulta deliberadamente ambigua.
    "tengo un problema de conexion",
    # Caso favorable para la busqueda por palabras clave.
    "la impresora no imprime aunque aparece conectada",
    # Otra relacion semantica con poco vocabulario compartido.
    "no escucho nada en el computador",
]


REFLEXION = """
La busqueda semantica funciono mejor en la consulta "se me olvido la llave para
entrar a mi perfil". El primer resultado fue la oracion sobre una clave de
acceso, aunque la consulta no utilizaba la palabra "clave". En cambio, la
busqueda por palabras clave recupero documentos sobre la aplicacion, internet y
wifi solo por compartir terminos frecuentes como "a", "la" y "se". Tambien fue
util para "no escucho nada en el computador", pues relaciono la consulta con el
documento sobre altavoces y sonido. La busqueda por palabras clave funciono
mejor, o al menos de forma mas transparente, en "la impresora no imprime aunque
aparece conectada", porque casi todos sus terminos aparecen literalmente en un
unico documento. Un resultado inesperado fue que la consulta ambigua "tengo un
problema de conexion" ubico primero el problema de inicio de sesion y no la
falla de internet. Esto muestra una limitacion de los embeddings: pueden
confundir temas cercanos, asignar puntajes altos a textos genericos y no
explican por que eligieron cada resultado. Ademas, la calidad depende de los
ejemplos y del idioma usados durante el entrenamiento. Mejoraria el corpus
agregando mas variantes reales de cada incidente y etiquetas por categoria.
Tambien eliminaria palabras vacias en la linea base y combinaria similitud
semantica con coincidencias lexicas mediante un ranking hibrido.
""".strip()


def cargar_modelo(nombre_modelo: str):
    """Carga un modelo local de sentence-transformers."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        mensaje = (
            "No se encontro la libreria 'sentence-transformers'.\n"
            "Instale las dependencias con:\n\n"
            "    pip install sentence-transformers numpy scikit-learn\n"
        )
        raise SystemExit(mensaje) from exc

    return SentenceTransformer(nombre_modelo)


def generar_embeddings(modelo, textos: list[str]) -> np.ndarray:
    """Genera una matriz de embeddings normalizados para los textos."""
    embeddings = modelo.encode(textos, normalize_embeddings=True)
    return np.asarray(embeddings)


def similitud_coseno(
    embedding_consulta: np.ndarray,
    embeddings_corpus: np.ndarray,
) -> np.ndarray:
    """Calcula la similitud coseno mediante producto punto normalizado."""
    return embeddings_corpus @ embedding_consulta


def buscar_semanticamente(
    consulta: str,
    corpus: list[str],
    embeddings_corpus: np.ndarray,
    modelo,
    top_k: int = 3,
) -> list[dict]:
    """Devuelve los top-k documentos semanticamente mas similares."""
    if top_k < 1:
        raise ValueError("top_k debe ser mayor que cero")

    embedding_consulta = generar_embeddings(modelo, [consulta])[0]
    puntajes = similitud_coseno(embedding_consulta, embeddings_corpus)
    limite = min(top_k, len(corpus))
    indices_ordenados = np.argsort(-puntajes, kind="stable")[:limite]

    resultados = []
    for posicion, indice in enumerate(indices_ordenados, start=1):
        resultados.append(
            {
                "rank": posicion,
                "indice": int(indice),
                "texto": corpus[indice],
                "score": float(puntajes[indice]),
            }
        )

    return resultados


def tokenizar_simple(texto: str) -> set[str]:
    """Convierte un texto en un conjunto de tokens en minusculas."""
    return set(re.findall(r"\b\w+\b", texto.lower()))


def buscar_por_palabras_clave(
    consulta: str,
    corpus: list[str],
    top_k: int = 3,
) -> list[dict]:
    """Ordena documentos segun la cantidad de palabras compartidas."""
    if top_k < 1:
        raise ValueError("top_k debe ser mayor que cero")

    tokens_consulta = tokenizar_simple(consulta)
    resultados = []

    for indice, texto in enumerate(corpus):
        coincidencias = tokens_consulta & tokenizar_simple(texto)
        resultados.append(
            {
                "indice": indice,
                "texto": texto,
                "score": len(coincidencias),
                "coincidencias": sorted(coincidencias),
            }
        )

    resultados.sort(key=lambda resultado: (-resultado["score"], resultado["indice"]))
    resultados = resultados[: min(top_k, len(corpus))]

    for posicion, resultado in enumerate(resultados, start=1):
        resultado["rank"] = posicion

    return resultados


def imprimir_resultados_semanticos(resultados: Iterable[dict]) -> None:
    """Imprime el ranking producido por los embeddings."""
    print("\nBusqueda semantica")
    for resultado in resultados:
        print(
            f"  {resultado['rank']}. indice={resultado['indice']} | "
            f"score={resultado['score']:.4f} | {resultado['texto']}"
        )


def imprimir_resultados_keyword(resultados: Iterable[dict]) -> None:
    """Imprime el ranking producido por coincidencias de palabras."""
    print("\nBusqueda por palabras clave")
    for resultado in resultados:
        coincidencias = ", ".join(resultado["coincidencias"]) or "sin coincidencias"
        print(
            f"  {resultado['rank']}. indice={resultado['indice']} | "
            f"score={resultado['score']} | coincidencias={coincidencias} | "
            f"{resultado['texto']}"
        )


def comparar_busquedas(
    consulta: str,
    corpus: list[str],
    embeddings_corpus: np.ndarray,
    modelo,
    top_k: int = 3,
) -> None:
    """Ejecuta e imprime ambos metodos de recuperacion para una consulta."""
    print("=" * 100)
    print(f"CONSULTA: {consulta}")
    print("=" * 100)

    resultados_semanticos = buscar_semanticamente(
        consulta,
        corpus,
        embeddings_corpus,
        modelo,
        top_k,
    )
    resultados_keyword = buscar_por_palabras_clave(consulta, corpus, top_k)

    imprimir_resultados_semanticos(resultados_semanticos)
    imprimir_resultados_keyword(resultados_keyword)
    print()


def main() -> None:
    """Genera el indice una vez y compara las consultas de prueba."""
    print("Cargando modelo de embeddings...")
    modelo = cargar_modelo(MODELO_EMBEDDINGS)

    print("Generando embeddings del corpus...")
    embeddings_corpus = generar_embeddings(modelo, CORPUS)

    print(f"Corpus: {len(CORPUS)} oraciones")
    print(f"Dimension de embeddings: {embeddings_corpus.shape[1]}\n")

    for consulta in CONSULTAS:
        comparar_busquedas(consulta, CORPUS, embeddings_corpus, modelo, top_k=3)

    print("REFLEXION")
    print("=" * 100)
    print(REFLEXION)


if __name__ == "__main__":
    main()
