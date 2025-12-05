from transformers import AutoImageProcessor, ResNetForImageClassification
from opensearchpy import OpenSearch
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F

INDEX = "cattle-image-index-split"
DIM = 2048

# -----------------------------
# Connect to OpenSearch
# -----------------------------
client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    http_auth=("admin", "Mukund@1927134"),
    use_ssl=False,
    verify_certs=False
)

# -----------------------------
# Load model
# -----------------------------
processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
model = ResNetForImageClassification.from_pretrained("microsoft/resnet-50")
model.eval()


# -----------------------------
# Embedding Function (SAME AS INDEXING)
# -----------------------------
def get_embedding(image_path):
    img = Image.open(image_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        fmap = outputs.hidden_states[-1]       # (1,2048,7,7)
        emb = torch.mean(fmap, dim=[2, 3])     # → (1,2048)
        emb = F.normalize(emb, p=2, dim=1)     # required for cosine similarity

    return emb.squeeze().numpy().tolist()


# -----------------------------
# COSINE SIMILARITY SEARCH
# -----------------------------
def identify_cattle(query_img, k=1):
    query_vector = get_embedding(query_img)

    body = {
        "size": k,
        "query": {
            "knn": {
                "embedding": {
                    "vector": query_vector,
                    "k": k
                }
            }
        }
    }

    response = client.search(index=INDEX, body=body)

    hit = response["hits"]["hits"][0]

    cattle_id = hit["_source"]["cattle_id"]
    cosine_score = hit["_score"]        # Already in cosine similarity scale (0–1)

    return cattle_id, cosine_score


# -----------------------------
# TEST
# -----------------------------
query_img_path = r"cattle_0300_DSCF3883.jpg"

cattle, score = identify_cattle(query_img_path)
print("Predicted Cattle:", cattle)
print("Cosine Similarity Score:", score)
