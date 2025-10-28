from sopa import HDStoryGenerator
from deep_translator import GoogleTranslator

nuevo = HDStoryGenerator()
nuevo.load("hdc_fairy_tales.pkl")

seed = "the king and the queen are in the church"
story = nuevo.generate_story(seed, length=60)
print("\n📖 Historia generada:\n")
print(story)

traducido = GoogleTranslator(source='en', target='es').translate(story)
print("\n\n\n\n📖 Historia traducida al español:\n")
print(traducido)