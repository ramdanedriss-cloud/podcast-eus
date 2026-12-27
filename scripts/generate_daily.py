"""Generates the next daily 5-minute French medical podcast for EUS Quotidien.

Designed to run inside GitHub Actions (100% cloud, even when the user's PC is off).
Expects:
  - GEMINI_API_KEY env var
  - topics.json & episodes.json in repo root
  - Optionally _source/source.pdf (checked out from private source repo)
"""
import asyncio
import datetime
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import edge_tts
import requests
from mutagen.mp3 import MP3
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
TOPICS_PATH = ROOT / "topics.json"
EPISODES_PATH = ROOT / "episodes.json"
AUDIO_DIR = ROOT / "audio"
SOURCE_PDF = ROOT / "_source" / "source.pdf"

VOICES = {
    "ALEX": "fr-FR-HenriNeural",
    "CAMILLE": "fr-FR-DeniseNeural",
}
RATE = "+25%"


def slugify(text: str) -> str:
    text = text.replace("œ", "oe").replace("Œ", "oe")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def clean_tts(text: str) -> str:
    text = re.sub(r"\*\*|__|`|~~", "", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    replacements = {
        "≥": " supérieur ou égal à ",
        "≤": " inférieur ou égal à ",
        "→": ", puis ",
        "±": " plus ou moins ",
        "μm": " micromètres ",
        "mm": " millimètres ",
        "cm": " centimètres ",
        "R0": "R zéro",
        "EUS": "écho-endoscopie",
        "FNA": "ponction à l'aiguille fine",
        "FNB": "biopsie à l'aiguille fine",
        "VBP": "voie biliaire principale",
        "TIPMP": "T-I-P-M-P",
        "GIST": "gist",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return re.sub(r"\s+", " ", text).strip()


def extract_chapter_text(topic: dict, page_offset: int) -> str:
    if not SOURCE_PDF.is_file():
        print("WARN: _source/source.pdf not found; falling back to chapter metadata only.")
        return ""
    reader = PdfReader(str(SOURCE_PDF))
    total = len(reader.pages)
    start_idx = max(0, topic["bookPage"] + page_offset - 1)
    end_book = topic.get("endBookPage", topic["bookPage"] + 8)
    end_idx = min(total, end_book + page_offset)
    if start_idx >= total:
        # Handle chapters whose printed TOC page exceeds PDF count
        start_idx = max(0, total - 15)
        end_idx = total
    chunks = []
    for i in range(start_idx, end_idx):
        txt = reader.pages[i].extract_text() or ""
        if txt.strip():
            chunks.append(txt.strip())
    joined = "\n\n".join(chunks)
    # Keep prompt crisp & bounded (~24k chars max)
    return joined[:24000]


def generate_script(topic: dict, chapter_text: str) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: GEMINI_API_KEY secret is not set.")
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

    source_block = (
        f"Voici le texte extrait du chapitre du livre :\n\n{chapter_text}\n\n"
        if chapter_text
        else "Appuie-toi sur tes connaissances médicales précises en écho-endoscopie digestive pour traiter ce chapitre avec rigueur.\n\n"
    )

    prompt = (
        f"Tu es scénariste d'un podcast médical français quotidien de 5 minutes appelé 'EUS Quotidien'.\n"
        f"Sujet du jour (unique et concret) : Chapitre {topic['number']} — {topic['title']} "
        f"(Section : {topic['section']}, Auteur : {topic['author']}).\n\n"
        f"{source_block}"
        f"Consignes éditoriales strictes :\n"
        f"- Dialogue naturel et vivant entre DEUX voix uniquement : ALEX (clinicien curieux qui pose les vraies questions de terrain) et CAMILLE (experte claire, directe et pragmatique).\n"
        f"- Longueur cible : 950 à 1100 mots au total (pour environ 4 min 30 à 5 min à vitesse 1,25x).\n"
        f"- Orienté pratique clinique concrète : quoi regarder, critères diagnostiques clés, pièges à éviter, conduite à tenir et messages directement applicables au bloc ou en consultation.\n"
        f"- Aucune surcharge statistique (pas de listes d'auteurs, d'années, de p-values ni de tailles de cohortes).\n"
        f"- Commence directement par le sujet médical du jour, sans jamais mentionner ces consignes ni faire d'introduction générale au livre.\n"
        f"- Retourne UNIQUEMENT un objet JSON valide de la forme :\n"
        f'  {{"segments": [{{"speaker": "ALEX", "text": "..."}}, {{"speaker": "CAMILLE", "text": "..."}}]}}'
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    resp = requests.post(
        url,
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.6,
                "responseMimeType": "application/json",
            },
        },
        timeout=90,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text[:500]}")
    raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(raw)
    segments = parsed.get("segments", [])
    if not segments:
        raise RuntimeError("Gemini returned empty segments.")
    return segments


async def synth_segment(speaker: str, text: str, out_path: Path, sem: asyncio.Semaphore):
    voice = VOICES.get(speaker.upper(), VOICES["CAMILLE"])
    cleaned = clean_tts(text)
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(cleaned, voice=voice, rate=RATE)
                await comm.save(str(out_path))
                return
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))


async def build_mp3(segments: list[dict], output_mp3: Path):
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / "_tmp_chunks"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(4)
    chunk_files = []
    tasks = []
    for i, seg in enumerate(segments):
        cf = tmp_dir / f"{i:03d}.mp3"
        chunk_files.append(cf)
        tasks.append(synth_segment(seg["speaker"], seg["text"], cf, sem))
    await asyncio.gather(*tasks)
    with output_mp3.open("wb") as out:
        for cf in chunk_files:
            out.write(cf.read_bytes())
    for cf in chunk_files:
        cf.unlink(missing_ok=True)
    tmp_dir.rmdir()


def main():
    topics_data = json.loads(TOPICS_PATH.read_text(encoding="utf-8"))
    pending = [t for t in topics_data["topics"] if t.get("status") == "pending"]
    if not pending:
        print("All topics have been published!")
        return

    topic = pending[0]
    today = datetime.datetime.utcnow().strftime("%Y-%m-%d")
    year = today[:4]
    num = topic["number"]
    slug = slugify(topic["title"])[:50]
    filename = f"{today}-ch{num:02d}-{slug}.mp3"
    rel_file = f"audio/{filename}"
    output_mp3 = AUDIO_DIR / filename

    print(f"Generating Ch. {num} [{topic['section']}]: {topic['title']}")
    chapter_text = extract_chapter_text(topic, topics_data.get("pageOffset", 12))
    print(f"Extracted {len(chapter_text)} chars from PDF.")

    segments = generate_script(topic, chapter_text)
    print(f"Generated {len(segments)} dialogue segments.")

    asyncio.run(build_mp3(segments, output_mp3))
    duration = round(MP3(str(output_mp3)).info.length, 1)
    size_bytes = output_mp3.stat().st_size
    print(f"Created {rel_file} ({duration}s, {size_bytes} bytes)")

    episodes = json.loads(EPISODES_PATH.read_text(encoding="utf-8")) if EPISODES_PATH.is_file() else []
    new_ep = {
        "id": f"ch{num:02d}-{slug}",
        "title": f"Ch. {num} — {topic['title']}",
        "speaker": topic["author"],
        "date": today,
        "year": year,
        "category": topic["section"],
        "file": rel_file,
        "sizeBytes": size_bytes,
        "duration": duration,
    }
    episodes.insert(0, new_ep)
    EPISODES_PATH.write_text(json.dumps(episodes, ensure_ascii=False, indent=2), encoding="utf-8")

    topic["status"] = "done"
    topic["publishedDate"] = today
    topic["file"] = rel_file
    TOPICS_PATH.write_text(json.dumps(topics_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Updated episodes.json and topics.json successfully.")


if __name__ == "__main__":
    main()
