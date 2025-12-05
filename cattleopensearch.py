from transformers import AutoImageProcessor, ResNetForImageClassification
from opensearchpy import OpenSearch
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
import os

# -----------------------------
# Connect to OpenSearch
# -----------------------------
client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    http_auth=("admin", "Mukund@1927134"),
    use_ssl=False,
    verify_certs=False
)

INDEX = "cattle-image-index"
DIM = 2048  # ResNet-50 embedding size


# -----------------------------
# Create COSINE Similarity Index
# -----------------------------
def create_index():
    if client.indices.exists(index=INDEX):
        print("Index already exists.")
        return

    body = {
        "settings": {
            "index.knn": True
        },
        "mappings": {
            "properties": {
                "cattle_id": {"type": "keyword"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": DIM,
                    "space_type": "cosinesimil"    # <--- important change here
                }
            }
        }
    }

    client.indices.create(index=INDEX, body=body)
    print("Cosine Index created:", INDEX)


# -----------------------------
# Load ResNet model
# -----------------------------
processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
model = ResNetForImageClassification.from_pretrained("microsoft/resnet-50")
model.eval()


# -----------------------------
# Embedding Function
# -----------------------------
def get_embedding(image_path):
    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        fmap = outputs.hidden_states[-1]     # (1,2048,7,7)
        emb = torch.mean(fmap, dim=[2, 3])   # → (1,2048)
        emb = F.normalize(emb, p=2, dim=1)   # normalize for cosine

    return emb.squeeze().numpy()


# -----------------------------
# Index cattle using AVERAGE embedding
# -----------------------------
def index_cattle_dataset(root_folder="cattle dataset"):
    doc_id = 1

    for cattle_id in os.listdir(root_folder):
        cattle_path = os.path.join(root_folder, cattle_id)
        if not os.path.isdir(cattle_path):
            continue

        print("Processing cattle:", cattle_id)

        embeddings = []

        # extract embeddings from all images
        for img_file in os.listdir(cattle_path):
            img_path = os.path.join(cattle_path, img_file)
            emb = get_embedding(img_path)
            embeddings.append(emb)

        # compute average embedding for this cattle
        avg_emb = np.mean(embeddings, axis=0).astype(float).tolist()

        # store only ONE DOCUMENT per cattle
        doc = {
            "cattle_id": cattle_id,
            "embedding": avg_emb
        }

        client.index(index=INDEX, id=doc_id, body=doc)
        doc_id += 1

    print("Dataset indexing completed using AVERAGE embeddings.")


# -----------------------------
# RUN
# -----------------------------
create_index()
index_cattle_dataset()
