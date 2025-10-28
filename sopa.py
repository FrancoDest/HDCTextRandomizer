import numpy as np
import random
import pickle
from collections import defaultdict, Counter
import math

# Dimensión de los vectores hiperdimensionales
VECTOR_DIMENSIONS = 3000


def create_random_vector():
    """Genera un vector hiperdimensional aleatorio con valores -1 o 1."""
    return np.random.choice([-1, 1], size=VECTOR_DIMENSIONS)


def cosine_similarity(vec_a, vec_b):
    """Calcula la similitud coseno entre dos vectores."""
    return np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))


class HDStoryGenerator:
    """
    Generador de historias basado en representaciones hiperdimensionales (HD)
    y modelos de lenguaje n-gram.
    """

    def __init__(self, n_gram_size=5):
        # Diccionario de vectores asociados a palabras
        self.word_vectors = {}
        # Transiciones de n-gramas -> lista de palabras siguientes
        self.transitions = defaultdict(list)
        # Conteo de ocurrencias para ponderar frecuencia
        self.transition_counts = defaultdict(Counter)
        # Tamaño del contexto n-grama (2 = bigrama, 3 = trigrama, etc.)
        self.n = n_gram_size
        # Cache de normas de vectores para evitar recalcular sqrt constantemente
        self._norm_cache = {}

    # ----------------------------------------------------
    # ENCODING Y APRENDIZAJE
    # ----------------------------------------------------

    def encode_word(self, word):
        """Devuelve el vector de una palabra, generándolo si no existe."""
        word = word.lower()
        if word not in self.word_vectors:
            vector = create_random_vector()
            self.word_vectors[word] = vector
            self._norm_cache[word] = np.linalg.norm(vector)
        return self.word_vectors[word]

    def learn_text(self, text):
        """
        Aprende las transiciones de n-gramas a partir de un texto.
        Registra qué palabras suelen seguir a cada secuencia de n palabras.
        """
        words = text.lower().split()

        for i in range(len(words) - self.n):
            context = tuple(words[i:i + self.n])
            next_word = words[i + self.n]

            # Guardamos la transición y su frecuencia
            self.transitions[context].append(next_word)
            self.transition_counts[context][next_word] += 1

            # Aseguramos que todos los vectores de palabras estén codificados
            for w in context + (next_word,):
                self.encode_word(w)

    # ----------------------------------------------------
    # GENERACIÓN DE TEXTO
    # ----------------------------------------------------

    def generate_story(self, seed_text, length=60):
        """
        Genera una historia usando el modelo aprendido.
        Combina frecuencia de aparición y similitud semántica entre palabras.
        """
        words = seed_text.lower().split()

        # Si la semilla es más corta que n, se completa con una frase base
        if len(words) < self.n:
            words = ["once", "upon", "a", "time"][:self.n]

        def get_candidates_with_backoff(context):
            """
            Devuelve las posibles palabras siguientes para un contexto dado.
            Si no hay coincidencias exactas, retrocede eliminando la palabra más antigua.
            """
            k = tuple(context)
            while k:
                if k in self.transitions:
                    return self.transitions[k]
                k = k[1:]  # backoff: quitar la primera palabra

            # Si no hay coincidencias, usar todas las palabras conocidas
            return list(self.word_vectors.keys())

        # Bucle principal de generación
        for _ in range(length):
            context = tuple(words[-self.n:])
            candidates = get_candidates_with_backoff(context)

            # Construir el vector de contexto (suma de vectores de palabras)
            context_vector = np.sum(
                [self.word_vectors.get(w, np.zeros(VECTOR_DIMENSIONS)) for w in context],
                axis=0
            )
            context_norm = np.linalg.norm(context_vector)

            # Frecuencias de aparición
            counts = Counter(candidates)
            unique_candidates = list(counts.keys())
            frequencies = [counts[c] for c in unique_candidates]

            # Calcular similitudes coseno entre el contexto y cada candidato
            similarities = []
            for candidate in unique_candidates:
                vec = self.word_vectors.get(candidate)
                if vec is None or context_norm == 0:
                    similarities.append(0.0)
                    continue

                vnorm = self._norm_cache.get(candidate)
                if vnorm is None:
                    vnorm = np.linalg.norm(vec)
                    self._norm_cache[candidate] = vnorm

                sim = 0.0 if vnorm == 0 else np.dot(context_vector, vec) / (context_norm * vnorm)
                similarities.append(sim)

            # Convertir similitudes a pesos positivos (softmax)
            beta = 5.0
            similarity_weights = [math.exp(beta * s) for s in similarities]

            # Combinar frecuencia y similitud
            final_weights = [f * w for f, w in zip(frequencies, similarity_weights)]
            if sum(final_weights) == 0:
                final_weights = frequencies

            # Seleccionar la próxima palabra según los pesos combinados
            next_word = random.choices(unique_candidates, weights=final_weights, k=1)[0]
            words.append(next_word)

        return " ".join(words)

    # ----------------------------------------------------
    # GUARDADO Y CARGA DEL MODELO
    # ----------------------------------------------------

    def save(self, filename="hdc_story.pkl"):
        """Guarda el modelo entrenado en un archivo pickle."""
        with open(filename, "wb") as f:
            pickle.dump((self.word_vectors, self.transitions, self.n), f)

    def load(self, filename="hdc_story.pkl"):
        """Carga un modelo previamente guardado."""
        with open(filename, "rb") as f:
            self.word_vectors, self.transitions, self.n = pickle.load(f)