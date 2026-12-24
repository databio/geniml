import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

# from geniml.io.io import Region, RegionSet
from gtars.models import Region, RegionSet
from gtars.tokenizers import Tokenizer

from geniml.region2vec.const import MAX_SENTENCE_LEN
from geniml.region2vec.main import Region2Vec, Region2VecExModel
from geniml.region2vec.utils import Region2VecDataset

DATA_FOLDER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "data"
)


@pytest.fixture
def universe_file():
    return os.path.join(DATA_FOLDER_PATH, "universe.uniq.bed")


def test_init_region2vec():
    model = Region2Vec(
        vocab_size=10000,
        embedding_dim=100,
    )
    assert model is not None


def test_make_region2vec_dataset():
    path_to_data = os.path.join(DATA_FOLDER_PATH, "gtok_sample/tokens.parquet.sample")
    dataset = Region2VecDataset(path_to_data)

    first = next(iter(dataset))
    assert all([isinstance(x, int) for x in first])


def test_region2vec_dataset_splits_long_documents(tmp_path):
    from gensim.models.word2vec import MAX_WORDS_IN_BATCH

    assert MAX_SENTENCE_LEN == MAX_WORDS_IN_BATCH

    docs = [list(range(25_000)), list(range(10)), list(range(MAX_SENTENCE_LEN))]
    path = tmp_path / "tokens.parquet"
    pq.write_table(pa.table({"tokens": docs}), path)

    chunks = list(Region2VecDataset(str(path)))
    assert [len(c) for c in chunks] == [10_000, 10_000, 5_000, 10, 10_000]
    assert sorted(t for c in chunks[:3] for t in c) == list(range(25_000))


def test_gensim_trains_on_every_token_of_a_long_document(tmp_path):
    """gensim stops reading a training job after MAX_SENTENCE_LEN tokens, so a long document
    has to arrive in pieces or most of it is never trained on."""
    from gensim.models import Word2Vec

    n_tokens = 2 * MAX_SENTENCE_LEN + 5_000
    path = tmp_path / "tokens.parquet"
    pq.write_table(pa.table({"tokens": [[i % 500 for i in range(n_tokens)]]}), path)

    dataset = Region2VecDataset(str(path), convert_to_str=True)
    # sample=0 turns off subsampling, which would otherwise drop tokens for its own reasons
    model = Word2Vec(vector_size=8, window=5, min_count=1, workers=1, seed=42, sample=0)
    model.build_vocab(dataset)
    trained, raw = model.train(dataset, epochs=1, total_words=model.corpus_total_words)

    assert raw == n_tokens
    assert trained == n_tokens  # only MAX_SENTENCE_LEN of them before the fix


@pytest.mark.skip(reason="Model is too big to download in the runner, takes too long.")
def test_pretrained_model():
    model = Region2VecExModel("databio/r2v-ChIP-atlas-hg38-v2")

    region = Region("chr1", 63403166, 63403785)
    embedding = model.encode(region)

    assert embedding is not None
    assert isinstance(embedding, np.ndarray)


def test_r2v_pytorch_forward():
    vocab_size = 10000
    embedding_dim = 100

    model = Region2Vec(vocab_size, embedding_dim)
    assert model is not None

    # create a random tensor with 10 tokens
    x = torch.randint(low=0, high=100, size=(10,))
    y = model.forward(x)
    assert y.shape == (10, 100)


def test_r2v_pytorch_tokenizer_is_file_on_disk(universe_file: str):
    model = Region2VecExModel(tokenizer=universe_file)
    assert model is not None
    assert (
        len(model.tokenizer) == 2_385
    )  # 2378 + 7 special tokens (unk, pad, mask, sep, cls, eos, bos)


def test_r2v_pytorch_exmodel_train(universe_file: str):
    model = Region2VecExModel(tokenizer=Tokenizer(universe_file))
    assert model is not None

    dataset = Region2VecDataset(
        os.path.join(DATA_FOLDER_PATH, "gtok_sample/tokens.parquet.sample"), convert_to_str=True
    )

    loss = model.train(dataset, epochs=10, min_count=1)
    assert loss


def test_r2v_pytorch_encode(universe_file: str):
    model = Region2VecExModel(tokenizer=Tokenizer(universe_file))
    assert model is not None

    # r = Region("chr1", 63403166, 63403785)
    # embedding = model.encode(r)
    # assert embedding is not None
    # assert isinstance(embedding, np.ndarray)
    # assert embedding.shape == (1, 100)

    rs = RegionSet(os.path.join(DATA_FOLDER_PATH, "to_tokenize.bed"))
    embedding = model.encode(rs)
    assert embedding is not None
    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (13, 100)


# def test_save_load_pytorch_exmodel(universe_file: str):
#     model = Region2VecExModel(tokenizer=Tokenizer(universe_file))
#     assert model is not None

#     dataset = Region2VecDataset(
#         os.path.join(DATA_FOLDER_PATH, "gtok_sample/"), convert_to_str=True
#     )
#     loss = model.train(dataset, epochs=10, min_count=1)

#     before_embedding = model.encode(Region("chr1", 63403166, 63403785))
#     assert loss
#     try:
#         # save the model
#         model.export(os.path.join(DATA_FOLDER_PATH, "test_model/"))
#         assert os.path.exists(os.path.join(DATA_FOLDER_PATH, "test_model/checkpoint.pt"))

#         # load in
#         model_loaded = Region2VecExModel.from_pretrained(
#             os.path.join(DATA_FOLDER_PATH, "test_model")
#         )

#         # the region embeddings should be the same
#         after_embedding = model_loaded.encode(Region("chr1", 63403166, 63403785))
#         assert np.allclose(before_embedding, after_embedding)

#     finally:
#         try:
#             os.remove(os.path.join(DATA_FOLDER_PATH, "test_model/checkpoint.pt"))
#             os.remove(os.path.join(DATA_FOLDER_PATH, "test_model/config.yaml"))
#             os.rmdir(os.path.join(DATA_FOLDER_PATH, "test_model/"))
#         except Exception as e:
#             # just try to remove it, if it doesn't work, then pass, means something
#             # else wrong occurred up the stack
#             print(e)
#             pass


@pytest.fixture
def tiny_model_dir(tmp_path):
    """A small random model exported to disk, with the universe it was built from."""
    torch.manual_seed(0)
    universe = os.path.join(DATA_FOLDER_PATH, "universe.bed")
    model = Region2VecExModel(tokenizer=Tokenizer(universe), embedding_dim=8)
    model.export(str(tmp_path))
    shutil.copy(universe, tmp_path / "universe.bed")
    return model, str(tmp_path)


TINY_REGIONS = [
    Region("chr1", 6160861, 6160900, ""),
    Region("chr1", 7403286, 7508170, ""),  # two universe regions
    Region("chrZZ", 100, 200, ""),  # no universe region
    Region("chr1", 10, 30, ""),
]


@pytest.mark.parametrize("mmap", [False, True])
def test_from_pretrained_gives_same_weights_and_vectors(tiny_model_dir, mmap):
    model, path = tiny_model_dir
    loaded = Region2VecExModel.from_pretrained(path, mmap=mmap)
    assert torch.equal(loaded.model.projection.weight, model.model.projection.weight)
    assert loaded.encode(TINY_REGIONS).tobytes() == model.encode(TINY_REGIONS).tobytes()


def test_huggingface_load_passes_revision(tiny_model_dir, monkeypatch):
    model, path = tiny_model_dir
    calls = []

    def fake_download(repo, filename, **kwargs):
        calls.append(kwargs)
        return os.path.join(path, filename)

    monkeypatch.setattr("geniml.region2vec.main.hf_hub_download", fake_download)
    loaded = Region2VecExModel("databio/tiny", revision="abc123", mmap=True)
    assert calls and all(c == {"revision": "abc123"} for c in calls)
    assert torch.equal(loaded.model.projection.weight, model.model.projection.weight)


def test_encode_accepts_tuples(tiny_model_dir):
    model, _ = tiny_model_dir
    triples = [(r.chr, r.start, r.end) for r in TINY_REGIONS]
    assert model.encode(triples).tobytes() == model.encode(TINY_REGIONS).tobytes()
    assert model.encode(triples[0]).tobytes() == model.encode(TINY_REGIONS[:1]).tobytes()
    with pytest.raises(TypeError):
        model.encode([1, 2, 3])


def test_embed_region_set_reads_bed_as_bedbase_does(tiny_model_dir):
    model, _ = tiny_model_dir
    # unsorted, so file order and gtars order give means that differ in the last bits
    bed = os.path.join(DATA_FOLDER_PATH, "to_tokenize2.bed")
    expected = np.mean(model.encode(RegionSet(bed)), axis=0)
    got = model.embed_region_set(bed)
    assert got.shape == (8,) and got.dtype == np.float32
    assert got.tobytes() == expected.tobytes()
