# Match WikiText passages to ISCED fields by embedding similarity and save their codes and scores.

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import torch
import csv
import json
import os
from tqdm import tqdm
import numpy as np

ISCED_ZERO_SHOT_LABELS = {
    "01": "education, teacher training, pedagogy, curriculum development, educational research, teaching methods, early childhood education, primary and secondary teacher preparation, educational policy, instructional design",
    "02": "arts, literature, history, philosophy, religion, languages, cultural studies, visual arts, performing arts, music, theatre, film, design, architecture studies, fine arts, heritage studies",
    "03": "social sciences, sociology, psychology, political science, economics, anthropology, archaeology, human geography, media studies, journalism, communication studies, library science, information science, demography, social research",
    "04": "business, management, finance, accounting, marketing, administration, commerce, business law, human resources, entrepreneurship, taxation, auditing, international business, corporate governance, supply chain management",
    "05": "natural sciences, physics, chemistry, biology, earth sciences, environmental science, astronomy, ecology, geology, mathematics, statistics, scientific research, laboratory studies, experimental sciences, applied mathematics",
    "06": "computer science, information and communication technologies, software development, programming, computer systems, database systems, networking, cybersecurity, artificial intelligence, machine learning, data science, IT administration, digital technologies",
    "07": "engineering, manufacturing, construction, architecture, mechanical engineering, civil engineering, electrical engineering, chemical engineering, industrial engineering, material science, energy technology, production technology, building and construction technology",
    "08": "agriculture, farming, forestry, fisheries, veterinary science, animal husbandry, plant production, crop science, horticulture, aquaculture, soil science, agricultural engineering, food science, forestry management, sustainable agriculture",
    "09": "health and welfare, medicine, nursing, dentistry, pharmacy, public health, clinical sciences, rehabilitation, health sciences, social work, care services, mental health, health promotion, physiotherapy, occupational therapy, welfare studies",
    "10": "services, tourism, hospitality, hotel management, travel services, transport services, security services, personal services, retail services, customer service, leisure and recreation management, event management, public services, cleaning and hygiene, logistics"
}

labels = list(ISCED_ZERO_SHOT_LABELS.values())
label_to_code = {v: k for k, v in ISCED_ZERO_SHOT_LABELS.items()}

# 2. Use SentenceTransformer for embedding-based classification
device = "cuda" if torch.cuda.is_available() else "cpu"

model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

# 3. Precompute label embeddings
label_embeddings = model.encode(
    labels,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# 4. Load dataset and prepare for classification
ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
print(f"Starting classification on {device} with {len(ds)} examples...")

base_path = "."
os.makedirs(base_path, exist_ok=True)
output_file = os.path.join(base_path, "classification_wikitext_isced_embeddings_expanded.csv")
checkpoint_file = os.path.join(base_path, "classification_checkpoint_embeddings_expanded.json")

flush_every = 100
batch_size = 128 

# 5. Check for existing checkpoint to resume processing
start_index = 0
total_processed = 0
last_processed_index = -1

if os.path.exists(checkpoint_file):
    with open(checkpoint_file, "r", encoding="utf-8") as fck:
        checkpoint = json.load(fck)
        start_index = checkpoint.get("last_index", -1) + 1
        total_processed = checkpoint.get("total_processed", 0)
        last_processed_index = checkpoint.get("last_index", -1)
        print(f"Loaded checkpoint: start_index={start_index}, total_processed={total_processed}")

mode = "a" if start_index > 0 and os.path.exists(output_file) else "w"

# 6. Classification loop with batching and checkpointing
with open(output_file, mode, newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["snippet", "isced_code", "score"])
    if mode == "w":
        writer.writeheader()

    batch_texts = []

    try:
        for idx, text in enumerate(tqdm(ds["text"], total=len(ds), desc="Embedding classification")):
            if idx < start_index:
                continue

            clean_text = text.strip()

            # wikitext-103 has many short lines and metadata lines starting with "=", we skip those for better classification quality
            if len(clean_text) < 200 or clean_text.startswith("="):
                continue

            batch_texts.append((idx, clean_text))

            if len(batch_texts) >= batch_size:
                texts_for_model = [t for _, t in batch_texts]

                # compute embeddings for the batch of texts
                text_embeddings = model.encode(
                    texts_for_model,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                )

                # cosine similarity (dot product because normalized)
                sims = np.dot(text_embeddings, label_embeddings.T)

                for (item_idx, snippet_text), sim_vec in zip(batch_texts, sims):
                    best_idx = int(np.argmax(sim_vec))
                    best_score = float(sim_vec[best_idx])
                    best_label = labels[best_idx]
                    isced_code = label_to_code[best_label]

                    writer.writerow({
                        "snippet": snippet_text,
                        "isced_code": isced_code,
                        "score": round(best_score, 4),
                    })

                    total_processed += 1
                    last_processed_index = item_idx

                batch_texts = []

                f.flush()
                if total_processed % flush_every == 0:
                    with open(checkpoint_file, "w", encoding="utf-8") as fck2:
                        json.dump({
                            "last_index": last_processed_index,
                            "total_processed": total_processed
                        }, fck2)
                    print(f"Flushed {total_processed} predictions...")

        # final batch
        if batch_texts:
            texts_for_model = [t for _, t in batch_texts]
            text_embeddings = model.encode(
                texts_for_model,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            sims = np.dot(text_embeddings, label_embeddings.T)

            for (item_idx, snippet_text), sim_vec in zip(batch_texts, sims):
                best_idx = int(np.argmax(sim_vec))
                best_score = float(sim_vec[best_idx])
                best_label = labels[best_idx]
                isced_code = label_to_code[best_label]

                writer.writerow({
                    "snippet": snippet_text,
                    "isced_code": isced_code,
                    "score": round(best_score, 4),
                })

                total_processed += 1
                last_processed_index = item_idx

        # final checkpoint
        with open(checkpoint_file, "w", encoding="utf-8") as fck2:
            json.dump({
                "last_index": last_processed_index,
                "total_processed": total_processed
            }, fck2)

        print(f"Done. Total processed: {total_processed}")

    except KeyboardInterrupt:
        print("Interrupted, saving checkpoint...")
        with open(checkpoint_file, "w", encoding="utf-8") as fck2:
            json.dump({
                "last_index": last_processed_index,
                "total_processed": total_processed
            }, fck2)

    except Exception as err:
        print(f"Error: {err}")
        with open(checkpoint_file, "w", encoding="utf-8") as fck2:
            json.dump({
                "last_index": last_processed_index,
                "total_processed": total_processed
            }, fck2)
        raise