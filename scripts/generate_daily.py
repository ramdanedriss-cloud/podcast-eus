"""Generates 1 or more daily 5-minute French medical podcasts for EUS Quotidien.

Designed to run inside GitHub Actions (100% cloud, even when the user's PC is off).
Expects:
  - GEMINI_API_KEY env var
  - EPISODE_COUNT env var (optional, default 1)
  - topics.json & episodes.json in repo root
  - Optionally _source/source.pdf (checked out from private source repo)
"""
import asyncio
import datetime
import json
import os
import re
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
# +15% keeps a dynamic podcast rhythm while avoiding chopped/slurred French medical terms
RATE = "+15%"


def slugify(text: str) -> str:
    text = text.replace("œ", "oe").replace("Œ", "oe")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


# Ordered longest-first / word-boundary safe replacements for fluent French TTS
ABBREV_REPLACEMENTS = [
    (r"\bEUS-FNB\b", "biopsie sous écho-endoscopie"),
    (r"\bEUS-FNA\b", "ponction sous écho-endoscopie"),
    (r"\bEE-FNA\b", "ponction sous écho-endoscopie"),
    (r"\bEE\b", "écho-endoscopie"),
    (r"\bEUS\b", "écho-endoscopie"),
    (r"\bVBP\b", "voie biliaire principale"),
    (r"\bCPP\b", "canal pancréatique principal"),
    (r"\bVCI\b", "veine cave inférieure"),
    (r"\bVMS\b", "veine mésentérique supérieure"),
    (r"\bAMS\b", "artère mésentérique supérieure"),
    (r"\bRCP\b", "réunion de concertation pluridisciplinaire"),
    (r"\bCPRE\b", "cholangiopancréatographie rétrograde endoscopique"),
    (r"\bBili-IRM\b", "bili-I-R-M"),
    (r"\bIRM\b", "I-R-M"),
    (r"\bTDM\b", "scanner"),
    (r"\bTEP-TDM\b", "tep-scanner"),
    (r"\bTEP\b", "tep"),
    (r"\bPAAF\b", "ponction à l'aiguille fine"),
    (r"\bFNA\b", "ponction à l'aiguille fine"),
    (r"\bFNB\b", "biopsie à l'aiguille fine"),
    (r"\bTIPMP\b", "tumeur intracanalaire papillaire et mucineuse du pancréas"),
    (r"\bGIST\b", "tumeur stromale gastro-intestinale"),
    (r"\bTNE\b", "tumeur neuroendocrine"),
    (r"\bADK\b", "adénocarcinome"),
    (r"\bRGO\b", "reflux gastro-œsophagien"),
    (r"\bMICI\b", "maladie inflammatoire chronique de l'intestin"),
    (r"\bHTP\b", "hypertension portale"),
    (r"\bPA\b", "pancréatite aiguë"),
    (r"\bPC\b", "pancréatite chronique"),
    (r"\bCHC\b", "carcinome hépatocellulaire"),
    (r"\bR0\b", "R zéro"),
    (r"\bR1\b", "R un"),
    (r"\bT1a\b", "T un a"),
    (r"\bT1b\b", "T un b"),
    (r"\bT1\b", "T un"),
    (r"\bT2\b", "T deux"),
    (r"\bT3\b", "T trois"),
    (r"\bT4\b", "T quatre"),
    (r"\bN0\b", "N zéro"),
    (r"\bN1\b", "N un"),
    (r"\bN2\b", "N deux"),
    (r"\bM0\b", "M zéro"),
    (r"\bM1\b", "M un"),
    (r"\b1ère\b", "première"),
    (r"\b1re\b", "première"),
    (r"\b1er\b", "premier"),
    (r"\b2ème\b", "deuxième"),
    (r"\b2e\b", "deuxième"),
    (r"\b3ème\b", "troisième"),
    (r"\b3e\b", "troisième"),
    (r"\b4e\b", "quatrième"),
    (r"\bmm\b", "millimètres"),
    (r"\bcm\b", "centimètres"),
    (r"\bμm\b", "micromètres"),
    (r"\bml\b", "millilitres"),
    (r"\bmL\b", "millilitres"),
    (r"\bmg\b", "milligrammes"),
    (r"\bmin\b", "minutes"),
    (r"\bsec\b", "secondes"),
    (r"\bG\b(?=\s|$|\.)", "gauges"),
]


def clean_tts(text: str) -> str:
    # Remove markdown & stray brackets that make TTS pause awkwardly
    text = re.sub(r"\*\*|__|`|~~|#", "", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = text.replace("[", "").replace("]", "")
    text = text.replace("(", ", ").replace(")", ", ")
    text = text.replace("«", "").replace("»", "")
    text = text.replace('"', "").replace("“", "").replace("”", "")

    # Symbol normalization
    for sym, word in [
        ("≥", " supérieur ou égal à "),
        ("≤", " inférieur ou égal à "),
        (">", " supérieur à "),
        ("<", " inférieur à "),
        ("→", ", puis "),
        ("±", " plus ou moins "),
        ("×", " fois "),
        ("%", " pour cent"),
        ("&", " et "),
        ("—", ", "),
        ("–", ", "),
        (";", ". "),
        ("…", "... "),
    ]:
        text = text.replace(sym, word)

    # Fix hyphenated line-break leftovers or double spaces
    text = re.sub(r"\b([A-Za-zÀ-ÿ]+)/([A-Za-zÀ-ÿ]+)\b", r"\1 ou \2", text)

    # Fix common French medical abbreviations so the voice pronounces them smoothly
    for pattern, repl in ABBREV_REPLACEMENTS:
        text = re.sub(pattern, repl, text)

    # Clean repeated punctuation and whitespace
    text = re.sub(r"\s*,\s*,+", ", ", text)
    text = re.sub(r"\s*,\s*\.", ".", text)
    text = re.sub(r"\.\s*,", ".", text)
    text = re.sub(r"\s+([,.?!:])", r"\1", text)
    text = re.sub(r"([,.?!])([^\s\d.])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_chapter_text(topic: dict, page_offset: int) -> str:
    if not SOURCE_PDF.is_file():
        return ""
    reader = PdfReader(str(SOURCE_PDF))
    total = len(reader.pages)
    start_idx = max(0, topic["bookPage"] + page_offset - 1)
    end_book = topic.get("endBookPage", topic["bookPage"] + 8)
    end_idx = min(total, end_book + page_offset)
    if start_idx >= total:
        start_idx = max(0, total - 15)
        end_idx = total
    chunks = []
    for i in range(start_idx, end_idx):
        txt = reader.pages[i].extract_text() or ""
        if txt.strip():
            chunks.append(txt.strip())
    return "\n\n".join(chunks)[:24000]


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
        f"Tu es scénariste d'un podcast médical français de 5 minutes appelé 'EUS Quotidien'.\n"
        f"Sujet du jour (unique et concret) : Chapitre {topic['number']} — {topic['title']} "
        f"(Section : {topic['section']}, Auteur : {topic['author']}).\n\n"
        f"{source_block}"
        f"Consignes éditoriales et de prononciation STRICTES (le texte sera lu par une synthèse vocale) :\n"
        f"- Dialogue naturel et vivant entre DEUX voix uniquement : ALEX (clinicien curieux) et CAMILLE (experte claire et pragmatique).\n"
        f"- Longueur cible : 900 à 1050 mots au total (~4 min 30 à 5 min).\n"
        f"- Écris TOUJOURS pour l'oreille : phrases courtes et fluides, ponctuation naturelle (virgules et points), aucun mot coupé, aucune parenthèse technique, aucun slash (/), aucun symbole mathématique.\n"
        f"- Écris TOUS les sigles et abréviations en toutes lettres pour éviter une prononciation hachée : dis 'écho-endoscopie' (jamais EE ni EUS), 'voie biliaire principale' (jamais VBP), 'canal pancréatique principal' (jamais CPP), 'scanner' (jamais TDM), 'ponction à l'aiguille fine' (jamais FNA ni PAAF), 'biopsie à l'aiguille fine' (jamais FNB), 'réunion de concertation pluridisciplinaire' (jamais RCP), 'pour cent' (jamais %), 'millimètres' (jamais mm), 'stade T un' ou 'T trois' (jamais T1 ou T3), 'N zéro' (jamais N0).\n"
        f"- Orienté pratique clinique concrète : quoi regarder, critères diagnostiques clés, pièges à éviter, conduite à tenir au bloc ou en consultation.\n"
        f"- Aucune surcharge statistique (pas de listes d'auteurs, d'années, de p-values ni de tailles de cohortes).\n"
        f"- Commence directement par le sujet médical du jour, sans introduction générale au livre.\n"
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
    if not cleaned:
        return
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(cleaned, voice=voice, rate=RATE)
                await comm.save(str(out_path))
                return
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(2.0 * (attempt + 1))


async def build_mp3(segments: list[dict], output_mp3: Path):
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / "_tmp_chunks"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(3)
    chunk_files = []
    tasks = []
    for i, seg in enumerate(segments):
        cf = tmp_dir / f"{i:03d}.mp3"
        chunk_files.append(cf)
        tasks.append(synth_segment(seg["speaker"], seg["text"], cf, sem))
    await asyncio.gather(*tasks)
    with output_mp3.open("wb") as out:
        for cf in chunk_files:
            if cf.is_file():
                out.write(cf.read_bytes())
    for cf in chunk_files:
        cf.unlink(missing_ok=True)
    tmp_dir.rmdir()


def generate_one(topics_data: dict) -> bool:
    pending = [t for t in topics_data["topics"] if t.get("status") == "pending"]
    if not pending:
        print("All topics have been published!")
        return False

    topic = pending[0]
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    year = today[:4]
    num = topic["number"]
    slug = slugify(topic["title"])[:50]
    filename = f"{today}-ch{num:02d}-{slug}.mp3"
    rel_file = f"audio/{filename}"
    output_mp3 = AUDIO_DIR / filename

    print(f"Generating Ch. {num} [{topic['section']}]: {topic['title']}", flush=True)
    chapter_text = extract_chapter_text(topic, topics_data.get("pageOffset", 12))
    segments = generate_script(topic, chapter_text)
    print(f"Generated {len(segments)} dialogue segments.", flush=True)

    asyncio.run(build_mp3(segments, output_mp3))
    duration = round(MP3(str(output_mp3)).info.length, 1)
    size_bytes = output_mp3.stat().st_size
    print(f"Created {rel_file} ({duration}s, {size_bytes} bytes)", flush=True)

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
    return True


def main():
    try:
        count = max(1, min(10, int(os.environ.get("EPISODE_COUNT", "1"))))
    except ValueError:
        count = 1
    topics_data = json.loads(TOPICS_PATH.read_text(encoding="utf-8"))
    created = 0
    for i in range(count):
        print(f"=== Episode {i + 1}/{count} ===", flush=True)
        if not generate_one(topics_data):
            break
        created += 1
    print(f"Done: created {created} episode(s).", flush=True)


if __name__ == "__main__":
    main()
