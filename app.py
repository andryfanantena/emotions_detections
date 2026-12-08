from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics.texture import Texture
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.progressbar import ProgressBar

from main import DetecteurEmotions, EMOTIONS_EN, EMOTIONS_FR, EMOTIONS_AFFICHEES
import cv2

class EmotionApp(App):
    title = "Détecteur d'émotions"

    def build(self):
        Window.size = (900, 700)
        self.detecteur = DetecteurEmotions()
        self.capture = cv2.VideoCapture(0)
        self.en_pause = False

        racine = BoxLayout(orientation="vertical", padding=8, spacing=8)

        # Flux caméra
        self.image = Image(allow_stretch=True, keep_ratio=True)
        racine.add_widget(self.image)

        # Émotion dominante
        self.label_emotion = Label(
            text="Aucun visage détecté", font_size="32sp",
            size_hint_y=None, height=60, bold=True,
        )
        racine.add_widget(self.label_emotion)

        # Barres de probabilité
        panneau = BoxLayout(orientation="vertical", size_hint_y=None,
                          height=25 * len(EMOTIONS_AFFICHEES))
        self.barres = {}
        for emo in EMOTIONS_AFFICHEES:
            ligne = BoxLayout(orientation="horizontal", spacing=8)
            ligne.add_widget(Label(text=EMOTIONS_FR[emo],
                                   size_hint_x=0.25, halign="right"))
            barre = ProgressBar(max=100, value=0)
            ligne.add_widget(barre)
            self.barres[emo] = barre
            panneau.add_widget(ligne)
        racine.add_widget(panneau)

        # Bouton pause / reprise
        self.bouton = Button(text="Pause", size_hint_y=None, height=45)
        self.bouton.bind(on_release=self.basculer_pause)
        racine.add_widget(self.bouton)

        if not self.capture.isOpened():
            self.label_emotion.text = "Caméra introuvable"
        else:
            Clock.schedule_interval(self.mettre_a_jour, 1.0 / 30.0)
        return racine

    def basculer_pause(self, *_):
        self.en_pause = not self.en_pause
        self.bouton.text = "Reprendre" if self.en_pause else "Pause"

    def mettre_a_jour(self, _dt):
        if self.en_pause:
            return
        ok, frame = self.capture.read()
        if not ok:
            return

        frame = cv2.flip(frame, 1)  # effet miroir
        emotion, probas = self.detecteur.analyser(frame)

        # Mise à jour de l'interface
        if emotion is None:
            self.label_emotion.text = "Aucun visage détecté"
            for barre in self.barres.values():
                barre.value = 0
        else:
            self.label_emotion.text = EMOTIONS_FR[emotion]
            total = sum(p for e, p in zip(EMOTIONS_EN, probas)
                        if e in self.barres) or 1.0
            for emo, p in zip(EMOTIONS_EN, probas):
                if emo in self.barres:
                    self.barres[emo].value = float(p) / total * 100

        # Affichage de l'image dans Kivy (Kivy a l'origine en bas à gauche)
        buf = cv2.flip(frame, 0).tobytes()
        texture = Texture.create(size=(frame.shape[1], frame.shape[0]),
                                 colorfmt="bgr")
        texture.blit_buffer(buf, colorfmt="bgr", bufferfmt="ubyte")
        self.image.texture = texture

    def on_stop(self):
        if self.capture is not None:
            self.capture.release()


if __name__ == "__main__":
    EmotionApp().run()
