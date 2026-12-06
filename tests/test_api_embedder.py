import numpy as np

from docqa.embed import ApiEmbedder


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def create(self, model, input):
        self.calls.append((model, list(input)))

        class D:
            def __init__(self, i, v):
                self.index, self.embedding = i, v

        class R:
            pass

        r = R()
        # returned out of order on purpose: the embedder must sort by index
        r.data = [D(i, [float(len(t)), 1.0, 0.0]) for i, t in reversed(list(enumerate(input)))]
        return r


class FakeClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


def test_api_embedder_batches_orders_and_normalises():
    client = FakeClient()
    e = ApiEmbedder("some-model", client=client)
    texts = [f"t{'x' * i}" for i in range(70)]
    v = e.documents(texts)
    assert v.shape == (70, 3)
    assert len(client.embeddings.calls) == 2                     # 64 + 6
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert v[5][0] > v[1][0]                                     # order preserved despite the shuffled reply
    assert e.calibrated is False


def test_api_query_ignores_prompt_names():
    e = ApiEmbedder("m", client=FakeClient())
    assert e.query("hello", prompt_name="QuestionAnswering").shape == (3,)
