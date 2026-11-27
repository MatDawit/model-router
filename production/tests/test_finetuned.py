import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import BertConfig, BertModel, BertTokenizer  # noqa: E402

from core.router.models.finetuned import FineTunedRouter  # noqa: E402

WORDS = ["hard", "tricky", "easy", "plain", "question", "about", "the", "a", "of", "this"]


@pytest.fixture(scope="module")
def tiny_encoder(tmp_path_factory):
    """A miniature BERT with a toy vocabulary, so the test is offline, CPU-only and fast."""
    folder = tmp_path_factory.mktemp("tiny_bert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    BertTokenizer(vocab={token: i for i, token in enumerate(vocab)}).save_pretrained(folder)
    config = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, max_position_embeddings=32)
    BertModel(config).save_pretrained(folder)
    return str(folder)


def _data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    texts, y = [], []
    for _ in range(n):
        small_hard, mid_hard = rng.random() < 0.5, rng.random() < 0.5
        words = list(rng.choice(["question", "about", "the", "a", "of", "this"], size=3))
        words.append("hard" if small_hard else "easy")
        words.append("tricky" if mid_hard else "plain")
        rng.shuffle(words)
        texts.append(" ".join(words))
        y.append([float(small_hard), float(mid_hard)])
    return texts, np.array(y)


def test_it_learns_which_word_signals_which_failure(tiny_encoder):
    texts, y = _data()
    model = FineTunedRouter(model_name=tiny_encoder, epochs=12, batch_size=32, lr=5e-3, head_lr=5e-3,
                            patience=12, max_length=16, device="cpu", verbose=False).fit(texts, y)
    p = model.predict_proba(texts)
    assert p.shape == (len(texts), 2)
    assert ((p >= 0) & (p <= 1)).all()
    assert p[y[:, 0] == 1, 0].mean() > p[y[:, 0] == 0, 0].mean() + 0.2  # "hard" -> small fails
    assert p[y[:, 1] == 1, 1].mean() > p[y[:, 1] == 0, 1].mean() + 0.2  # "tricky" -> mid fails


def test_it_records_one_history_row_per_epoch(tiny_encoder):
    texts, y = _data(n=120)
    model = FineTunedRouter(model_name=tiny_encoder, epochs=3, patience=3, max_length=16,
                            device="cpu", verbose=False).fit(texts, y)
    assert [h["epoch"] for h in model.history_] == [1, 2, 3]
