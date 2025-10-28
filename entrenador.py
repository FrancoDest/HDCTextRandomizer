import re
from pathlib import Path
from sopa import HDStoryGenerator 


path = Path("/Users/francodestefano/Repos/entregaIA/fairy_tales")
corpus = ""

clean_re = re.compile(r"[^a-zA-ZáéíóúüñÁÉÍÓÚÜÑ0-9\s]")

for txt in path.glob("*.txt"):
    try:
        with open(txt, encoding="utf-8") as f:
            content = f.read()
    except UnicodeDecodeError:
        with open(txt, encoding="latin-1") as f:
            content = f.read()

    # Normalizar: minúsculas, quitar puntuación, colapsar espacios
    content = content.lower()
    content = clean_re.sub(" ", content)
    content = re.sub(r"\s+", " ", content).strip()
    corpus += content + "\n"

print("Tamaño del corpus:", len(corpus))
print("Primeros 500 caracteres:\n", corpus[:500])


hdc = HDStoryGenerator(n_gram_size=3)
hdc.learn_text(corpus)
hdc.save("hdc_fairy_tales.pkl")

print("✅ Modelo entrenado con éxito y guardado en 'hdc_fairy_tales.pkl'")
