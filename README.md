# 🇲🇦 Visual RAG — Identification de Lieux Touristiques Marocains

> Système de reconnaissance visuelle de sites patrimoniaux marocains alimenté par l'IA locale — sans cloud, sans API payante.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)
![Ollama](https://img.shields.io/badge/Ollama-local-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vectorstore-purple)
![CLIP](https://img.shields.io/badge/CLIP-ViT--B%2F32-orange)
![License](https://img.shields.io/badge/Licence-MIT-lightgrey)

---

##  Description

**Visual RAG Tourisme** est une application d'intelligence artificielle locale qui permet d'**identifier un lieu touristique marocain à partir d'une simple photo** et de **générer automatiquement une fiche historique** en langage naturel.

Le système repose sur l'architecture **Visual RAG** (*Retrieval-Augmented Generation*) :

1. Une photo est encodée en vecteur sémantique par **CLIP**
2. Le vecteur est comparé à une base d'images indexées dans **ChromaDB**
3. Le lieu le plus similaire est identifié par similarité cosinus
4. Un **LLM local via Ollama** génère une fiche historique enrichie

Tout tourne **100% en local** — aucune donnée ne quitte votre machine.

-

---

##  Stack technique

| Composant | Outil | Rôle |
|-----------|-------|------|
| Embedding visuel | `CLIP ViT-B/32` | Transformer pixels → vecteurs 512D |
| Vector Store | `ChromaDB` | Stockage et recherche par similarité |
| LLM local | `Ollama` + `llama3.2` | Génération de fiches historiques |
| Interface | `Streamlit` | Application web interactive |
| Traitement image | `Pillow` | Chargement et conversion des images |

---

## 📁 Structure du projet

```
visual_rag_tourisme/
│
├── app.py                          # Application Streamlit
├── metadata.json                   # Métadonnées des lieux touristiques
├── visual_rag_tourisme_COMPLET.ipynb  # Notebook principal (exercices résolus)
│
├── dataset/                        # Images de référence pour l'indexation
│   ├── tour_hassan/
│   ├── volubilis/
│   ├── cascades_sefrou/
│   ├── ait_benhaddou/
│   └── medersa_bou_inania/
│
├── test_images/                    # Images pour tester le système
├── chroma_db/                      # Base vectorielle (généré automatiquement)
└── venv_visual_rag/                # Environnement virtuel Python
```

---

##  Installation

### Prérequis

- Python 3.10+
- [Ollama](https://ollama.ai) installé et actif
- Conda ou venv



### . Créer l'environnement

```bash
# Avec conda
conda create -n visual_rag python=3.11 -y
conda activate visual_rag

# Ou avec venv
python -m venv venv_visual_rag
venv_visual_rag\Scripts\activate   # Windows
source venv_visual_rag/bin/activate  # Linux/macOS
```

### . Installer les dépendances

```bash
pip install streamlit chromadb sentence-transformers torch torchvision Pillow requests numpy tqdm
```

### . Télécharger le modèle LLM

```bash
# Vérifier qu'Ollama tourne
ollama list

# Télécharger un modèle si nécessaire
ollama pull llama3.2
```

### . Ajouter vos images dans `dataset/`

Placez des photos JPG/PNG de chaque lieu dans le dossier correspondant, puis vérifiez que les noms correspondent à ceux déclarés dans `metadata.json`.

---

## 🚀 Lancement

### Étape 1 — Indexer les images (une seule fois)

Ouvrez `visual_rag_tourisme_COMPLET.ipynb` dans Jupyter et exécutez les cellules dans l'ordre jusqu'à la cellule 4 :

```python
# Cellule 4 — décommenter et exécuter
metadata = charger_metadata(CONFIG["METADATA_PATH"])
n_indexed = index_images(clip_model, collection, metadata, CONFIG["DATASET_PATH"])
```

### Étape 2 — Lancer l'application

```bash
python -m streamlit run app.py
```

Ouvrez **http://localhost:8501** dans votre navigateur.

---

##  Utilisation

1. Uploadez une photo d'un lieu touristique marocain
2. Posez une question au guide IA (ou gardez la question par défaut)
3. Cliquez sur **Identifier et générer la fiche**
4. Consultez les lieux candidats avec leur score de similarité
5. Lisez la fiche historique générée par le LLM

---

##  Architecture Visual RAG

```
Photo uploadée
      │
      ▼
┌─────────────┐
│  CLIP       │  → Vecteur 512D
│  ViT-B/32   │
└──────┬──────┘
       │ Similarité cosinus
       ▼
┌─────────────┐
│  ChromaDB   │  → Lieu identifié + métadonnées
│  Vector DB  │
└──────┬──────┘
       │ Contexte enrichi
       ▼
┌─────────────┐
│  Ollama     │  → Fiche historique en français
│  llama3.2   │
└─────────────┘
```





##  Licence

MIT — libre d'utilisation, de modification et de distribution.
