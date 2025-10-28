## HDC Text Randomizer — Generador de cuentos

Un pequeño proyecto que entrena un generador de texto basado en n-gramas y vectores binarios de alta dimensión (estilo HyperDimensional Computing) para producir historias tipo "fairy tale" a partir de un corpus. El flujo es simple: preparar corpus -> entrenar -> generar.

### Resumen rápido
- Coloca los archivos del dataset (colección de cuentos) en una carpeta llamada `fairy_tales` en la raíz del repositorio.
- Ejecuta `entrenador.py` para construir el modelo y guardarlo como `hdc_fairy_tales.pkl`.
- Ejecuta `prueba.py` para generar una historia a partir de un `seed` (texto semilla) y ver su traducción al español.

### Instalación (paso a paso)

Recomendado: usa un entorno virtual (venv, conda, etc.).

1) Crear y activar entorno virtual (ejemplo con venv):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Instalar dependencias mínimas:

```bash
pip install -r requirements.txt
```

3) Descargar el dataset de Kaggle (manual o con `kaggle` CLI):

- Enlace del dataset: https://www.kaggle.com/datasets/annbengardt/fairy-tales-from-around-the-world?resource=download

Si prefieres usar la CLI de Kaggle (opcional):

```bash
# instalar la CLI (opcional)
pip install kaggle
# luego configura tu token JSON en ~/.kaggle/kaggle.json
# descargar y descomprimir directamente a la carpeta requerida
kaggle datasets download -d annbengardt/fairy-tales-from-around-the-world -p fairy_tales --unzip
```

4) Verifica que la carpeta `fairy_tales/` contiene `.txt` con los cuentos.

5) Entrenar (construir el archivo de modelo):

```bash
python3 entrenador.py
```

Esto generará `hdc_fairy_tales.pkl` en la raíz del proyecto.

6) Generar una historia de prueba:

```bash
python3 prueba.py
```

`prueba.py` carga `hdc_fairy_tales.pkl`, genera una historia comenzando por el `seed` que pongas en el archivo y luego la traduce al español (usa `deep_translator`).

### ¿Qué hace el `seed` y cómo influye?

- El `seed` es el texto inicial (semilla) en inglés que le das al generador. El modelo usa las últimas `n` palabras del `seed` como contexto (donde `n` es `n_gram_size` que se ajusta en `HDStoryGenerator`).
- Si el `seed` es más largo y más específico, la historia tenderá a continuar en esa dirección temáticamente. Por ejemplo, `"Once upon a time in a dark forest"` tiende a generar continuaciones relacionadas con bosques, oscuridad o personajes que encajan en ese contexto.
- Si el `seed` es más corto que `n`, el sistema usa por defecto un fallback en inglés (`"once upon a time"`) para iniciar la generación.

Consejo: prueba diferentes seeds para variar tono, personaje y escenario.

### Qué hace este repositorio (explicación general)

- `entrenador.py`: lee todos los `.txt` en `fairy_tales/`, concatena el corpus y construye un modelo simple que registra transiciones n-gram (contexto -> siguiente palabra). Guarda el modelo en `hdc_fairy_tales.pkl`.
- `sopa.py`: contiene la clase `HDStoryGenerator` que implementa:
  - un diccionario de vectores aleatorios binarios (+1/-1) por palabra (inspirado en representaciones de alta dimensión o HDC)
  - una estructura de transiciones (n-gram -> lista/contador de palabras siguientes)
  - generación de texto con backoff n-gram y muestreo ponderado por similitud coseno entre el vector de contexto y vectores candidatos
  - caché de normas y optimizaciones para acelerar el cálculo
- `prueba.py`: ejemplo de uso — carga el modelo, genera texto a partir de un seed y lo traduce al español.

### Principios y teorías detrás (resumen accesible)

- Markov / n-gram models: el generador usa contextos de longitud `n` para predecir la siguiente palabra. Esto es un modelo de tipo Markov donde la probabilidad del siguiente token depende solo de los últimos `n` tokens.
- Hyperdimensional Computing (HDC) / Representaciones vectoriales binarias: cada palabra se codifica como un vector bipolar aleatorio en un espacio de alta dimensión (aquí, por defecto, 10000 dimensiones). Estas representaciones son aproximadamente ortogonales entre palabras diferentes y permiten operaciones de similitud (producto punto / coseno) para medir compatibilidad semántica aproximada.
- Similitud coseno y muestreo ponderado: para decidir la siguiente palabra usamos una mezcla de frecuencia (qué tan habitual es el candidato tras ese contexto) y similitud coseno entre el vector de contexto (suma de vectores de las palabras del contexto) y los vectores candidatos. Esto ayuda a preferir continuaciones que encajen semánticamente.
- Backoff y pruning: si no hay candidatos para el n-gram completo, el sistema retrocede a (n-1)-gram, etc. Además se limita el número de candidatos considerados para mantener la generación rápida.

### Parámetros ajustables y recomendaciones
- `DIMENSIONS` en `sopa.py`: dimensión de los vectores. Reducirlo (ej. 2000 o 1000) acelera generación pero reduce la calidad semántica. Si cambiaslo, considera re-entrenar.
- `n_gram_size` al crear `HDStoryGenerator(n_gram_size=3)`: mayor `n` aumenta coherencia local pero necesita más corpus para cubrir combinaciones.
- `beta` en `generate_story`: controla cuánto pesa la similitud coseno (mayor beta = más sesgo hacia similitud, menor = más aleatoriedad basada en frecuencia).

### Dependencias
Archivo `requirements.txt` incluido. Instalación recomendada con `pip install -r requirements.txt`.

### Archivos importantes
- `entrenador.py` — crea `hdc_fairy_tales.pkl`
- `sopa.py` — núcleo del generador (`HDStoryGenerator`)
- `prueba.py` — script de ejemplo para generar y traducir
