from src.indexing.embeddings import LocalEmbedder

class FakeModel:
    def get_sentence_embedding_dimension(self): return 3
    def encode(self, texts, **kwargs): return [[float(len(text)), 1.0, 0.0] for text in texts]

def fake_embedder():
    embedder = LocalEmbedder.__new__(LocalEmbedder)
    embedder.model_name = "fake"
    embedder.model = FakeModel()
    return embedder

def test_embed_texts_returns_vectors():
    embedder = fake_embedder()
    assert embedder.dimension == 3
    assert embedder.embed_texts(["hello"])[0] == [5.0, 1.0, 0.0]

def test_empty_texts_returns_empty_list():
    assert fake_embedder().embed_texts([]) == []

def test_empty_query_is_rejected():
    try: fake_embedder().embed_query("   ")
    except ValueError as error: assert "empty" in str(error)
    else: raise AssertionError("Expected ValueError")

