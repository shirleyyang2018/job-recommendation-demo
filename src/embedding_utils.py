from sentence_transformers import SentenceTransformer

_model = None

def load_model(model_name: str = "all-MiniLM-L6-v2"):
    global _model
    if _model is None:
        _model = SentenceTransformer(model_name)
    return _model

def get_embedding(text: str):
    model = load_model()
    return model.encode([text])[0]
