# Dataset Hub 🎯 (Data Collection & Auto-Labeling)

Ce dossier regroupe tous les outils et données pour la préparation, l'annotation automatique et la constitution du dataset pour l'entraînement des modèles de Pitch Keypoints.

## 📁 Contenu du dossier :
- **`auto_label_pnlcalib_teacher.py`** : Script d'extraction et d'auto-annotation automatique (SOTA PnLCalib Teacher) pour annoter n'importe quelle vidéo de football.
- **`PnLCalib_teacher/`** : Architecture du modèle Teacher (Dual-HRNetV2-w48) et poids pré-entraînés (`SV_kp`, `SV_lines`).
- **`data/`** : Le dataset généré prêt pour l'entraînement :
  - `images/` : Images extraites des vidéos.
  - `labels/` : Annotations YOLO-Pose (format standard 104 valeurs pour 33 points FIFA).
  - `preview/` : Visualisations avec squelette projeté pour vérifier la précision.
  - `data.yaml` : Fichier de configuration YOLO prêt à l'emploi.

---

## 🚀 Comment lancer la collecte / auto-annotation :

Depuis la racine du projet :
```powershell
python dataset_hub/auto_label_pnlcalib_teacher.py --video "C:\Users\hp\Videos\Video Project 2.mp4" --num-frames 50 --no-refine
```

Ou en entrant directement dans le dossier :
```powershell
cd dataset_hub
python auto_label_pnlcalib_teacher.py --video "C:\Users\hp\Videos\Video Project 2.mp4" --num-frames 50 --no-refine
```

### Options utiles :
- `--video` : Chemin de la vidéo à annoter.
- `--num-frames` : Nombre de frames à extraire et annoter (ex: 50, 100).
- `--stride` : Intervalle de frames (ex: `--stride 30` pour prendre une frame chaque seconde).
- `--no-refine` : Recommandé sur CPU pour une extraction ultra-rapide (10x plus rapide).
