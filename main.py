import os
import shutil
import tempfile
import urllib.request
from collections import deque

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/"
    "emotion_ferplus/model/emotion-ferplus-8.onnx"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "emotion-ferplus-8.onnx")

# Ordre des sorties du modèle FER+
EMOTIONS_EN = ["neutral", "happiness", "surprise", "sadness",
               "anger", "disgust", "fear", "contempt"]

EMOTIONS_FR = {
    "neutral": "Neutre",
    "happiness": "Joie",
    "surprise": "Surprise",
    "sadness": "Tristesse",
    "anger": "Colère",
    "disgust": "Dégoût",
    "fear": "Peur",
    "contempt": "Mépris",
}

# Couleurs BGR du cadre autour du visage (OpenCV)
COULEURS_BGR = {
    "neutral": (200, 200, 200),
    "happiness": (0, 215, 255),
    "surprise": (255, 200, 0),
    "sadness": (255, 100, 50),
    "anger": (0, 0, 255),
    "disgust": (0, 160, 0),
    "fear": (200, 0, 150),
    "contempt": (120, 120, 120),
}

LISSAGE = 5  # nombre de frames utilisées pour stabiliser le résultat


# --------------------------------------------------------------------------
# Détecteur d'émotions et accès caméra (OpenCV uniquement)
# --------------------------------------------------------------------------
class DetecteurEmotions:
    def __init__(self):
        self._telecharger_modele()

        # Lecture du modèle en mémoire : évite les problèmes de chemins
        # contenant des accents sous Windows.
        with open(MODEL_PATH, "rb") as f:
            donnees = np.frombuffer(f.read(), dtype=np.uint8)
        self.net = cv2.dnn.readNetFromONNX(donnees)

        # Idem pour la cascade de Haar : copie dans un dossier temporaire
        # (chemin ASCII) avant chargement.
        dst = os.path.join(tempfile.gettempdir(), "haarcascade_face.xml")
        try:
            src = os.path.join(cv2.data.haarcascades,
                               "haarcascade_frontalface_default.xml")
            shutil.copyfile(src, dst)
        except (AttributeError, FileNotFoundError):
            # Fichier absent du paquet OpenCV (ex. OpenCV 5) : on le télécharge
            if not os.path.exists(dst) or os.path.getsize(dst) < 10_000:
                print("Téléchargement de la cascade de détection de visage...")
                urllib.request.urlretrieve(CASCADE_URL, dst)
        self.cascade = cv2.CascadeClassifier(dst)
        if self.cascade.empty():
            raise RuntimeError("Impossible de charger la cascade de Haar")

        self.historique = deque(maxlen=LISSAGE)

    @staticmethod
    def _telecharger_modele():
        if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
            return
        print("Téléchargement du modèle d'émotions (une seule fois)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        if os.path.getsize(MODEL_PATH) < 1_000_000:
            os.remove(MODEL_PATH)
            raise RuntimeError("Téléchargement du modèle incomplet, relancez.")
        print("Modèle téléchargé :", MODEL_PATH)

    def predire(self, gris, visage):
        """Retourne un vecteur de probabilités (8 émotions) pour un visage."""
        x, y, w, h = visage
        roi = cv2.resize(gris[y:y + h, x:x + w], (64, 64))
        blob = roi.astype(np.float32).reshape(1, 1, 64, 64)
        self.net.setInput(blob)
        scores = self.net.forward().flatten()
        exp = np.exp(scores - scores.max())  # softmax
        return exp / exp.sum()

    def analyser(self, frame):
        """
        Détecte le plus grand visage, dessine un cadre sur `frame`
        et retourne (emotion, probabilités) ou (None, None).
        """
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gris = cv2.equalizeHist(gris)
        visages = self.cascade.detectMultiScale(
            gris, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
        )

        if len(visages) == 0:
            self.historique.clear()
            return None, None

        # On garde le visage le plus grand
        visage = max(visages, key=lambda f: f[2] * f[3])
        probas = self.predire(gris, visage)

        # Lissage temporel pour éviter le clignotement
        self.historique.append(probas)
        probas_moy = np.mean(self.historique, axis=0)
        emotion = EMOTIONS_EN[int(np.argmax(probas_moy))]

        x, y, w, h = visage
        cv2.rectangle(frame, (x, y), (x + w, y + h), COULEURS_BGR[emotion], 3)
        return emotion, probas_moy