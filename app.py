import streamlit as st
import sys
import json
import numpy as np
from pathlib import Path
from PIL import Image
import requests
import chromadb
from sentence_transformers import SentenceTransformer

# ── Configuration ────────────────────────────────────────────────────────────
CONFIG = {
    "CHROMA_PATH"     : Path("chroma_db"),
    "COLLECTION_NAME" : "lieux_touristiques_maroc",
    "CLIP_MODEL"      : "clip-ViT-B-32",
    "OLLAMA_URL"      : "http://localhost:11434",
    "LLM_MODEL"       : "llama3.2:latest",
    "N_RESULTS"       : 3,
}

SYSTEM_PROMPT = """
Tu es un guide touristique expert spécialisé dans le patrimoine historique et culturel du Maroc.
Tu t'exprimes de manière élégante et pédagogique, comme si tu guidais un visiteur sur place.
Utilise UNIQUEMENT les informations fournies. Réponds TOUJOURS en français.
Structure : présentation -> histoire -> anecdote -> conseil visite.
""".strip()

# ── Chargement des ressources (mis en cache par Streamlit) ───────────────────
@st.cache_resource
def load_clip():
    return SentenceTransformer(CONFIG["CLIP_MODEL"])

@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path=str(CONFIG["CHROMA_PATH"]))
    return client.get_or_create_collection(
        name=CONFIG["COLLECTION_NAME"],
        metadata={"hnsw:space": "cosine"},
    )

# ── Fonctions métier ─────────────────────────────────────────────────────────
def rechercher_lieu(image: Image.Image, clip_model, collection, n_results: int = 3):
    embedding = clip_model.encode(image).tolist()
    raw = collection.query(
        query_embeddings=[embedding],
        n_results=n_results,
        include=["metadatas", "documents", "distances"],
    )
    results = []
    for rang, (meta, dist) in enumerate(
        zip(raw["metadatas"][0], raw["distances"][0]), start=1
    ):
        results.append({
            "rang"    : rang,
            "nom"     : meta.get("nom", "Inconnu"),
            "ville"   : meta.get("ville", "N/A"),
            "histoire": meta.get("histoire", ""),
            "score"   : round(1 - dist, 4),
        })
    return results


def generate_response(context: dict, question: str) -> str:
    prompt = (
      f"=== LIEU IDENTIFIE ===\n"
      f"Nom    : {context['nom']}\n"
      f"Ville  : {context['ville']}\n"
      f"Histoire:\n{context['histoire']}\n"
      f"====================\n\n"
     f"QUESTION : {question}"
)
    payload = {
        "model": CONFIG["LLM_MODEL"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.7, "num_predict": 512},
    }
    try:
        resp = requests.post(
            f"{CONFIG['OLLAMA_URL']}/api/chat", json=payload, timeout=120
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        return "Erreur : Ollama n'est pas accessible. Lancez 'ollama serve' dans un terminal."
    except Exception as e:
        return f"Erreur inattendue : {e}"


# ── Interface Streamlit ───────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Visual RAG — Tourisme Marocain",
        page_icon=":",
        layout="wide",
    )

    # Titre
    st.title("Visual RAG — Identification de lieux touristiques marocains")
    st.markdown(
        "Uploadez une photo d'un lieu touristique marocain et obtenez "
        "une fiche historique générée par IA."
    )
    st.divider()

    # Chargement des ressources
    with st.spinner("Chargement du modèle CLIP..."):
        clip_model = load_clip()
    with st.spinner("Connexion à ChromaDB..."):
        collection = load_collection()

    n_docs = collection.count()
    if n_docs == 0:
        st.warning(
            "La base de données est vide. "
            "Exécutez d'abord la Cellule 4 du notebook pour indexer les images."
        )
        st.stop()

    st.success(f"Base de données : {n_docs} images indexées")

    # Colonnes
    col_input, col_output = st.columns([1, 1], gap="large")

    with col_input:
        st.subheader("Image à identifier")
        uploaded = st.file_uploader(
            "Uploadez une photo (JPG, PNG)",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        question = st.text_area(
            "Question pour le guide",
            value="Parle-moi de ce lieu. Quelle est son histoire et que faut-il voir ?",
            height=80,
        )
        n_results = st.slider("Nombre de lieux candidats", 1, 5, 3)
        go = st.button("Identifier et générer la fiche", type="primary", use_container_width=True)

        if uploaded:
            st.image(uploaded, caption="Image uploadée", use_container_width=True)

    with col_output:
        st.subheader("Résultats")

        if go and uploaded:
            image = Image.open(uploaded).convert("RGB")

            # Retrieval
            with st.spinner("Recherche dans la base vectorielle..."):
                resultats = rechercher_lieu(image, clip_model, collection, n_results)

            if not resultats:
                st.error("Aucun résultat. Base de données vide ?")
                st.stop()

            # Affichage des candidats
            st.markdown("**Lieux candidats (similarité cosinus) :**")
            for r in resultats:
                pct = int(r["score"] * 100)
                label = f"#{r['rang']} {r['nom']} ({r['ville']})"
                st.progress(pct, text=f"{label} — {r['score']:.4f}")

            st.divider()

            # Génération
            lieu_principal = resultats[0]
            st.markdown(f"**Lieu identifié : {lieu_principal['nom']} ({lieu_principal['ville']})**")
            st.caption(f"Score de confiance : {lieu_principal['score']:.2%}")

            with st.spinner(f"Génération de la fiche via Ollama ({CONFIG['LLM_MODEL']})..."):
                reponse = generate_response(lieu_principal, question)

            st.markdown("**Fiche du guide touristique IA :**")
            st.markdown(reponse)

        elif go and not uploaded:
            st.warning("Uploadez une image d'abord.")
        else:
            st.info("Uploadez une image et cliquez sur le bouton pour commencer.")

    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        st.json({
            "modele_CLIP"  : CONFIG["CLIP_MODEL"],
            "modele_LLM"   : CONFIG["LLM_MODEL"],
            "ollama_url"   : CONFIG["OLLAMA_URL"],
            "images_indexees": n_docs,
        })
        st.divider()
        st.caption("Hackathon Visual RAG — Tourisme Marocain")


if __name__ == "__main__":
    main()
