import pytest

from recsys.config import load_config

DATA = """
[data]
folder = "data/mpd"
max_playlists = 5000
min_playlist_len = 4
min_freq = 2
song_key = "track_name"
vocab_from = "all"
context_length = 10
input_length = 10
test_split = 0.1
val_size = 3000
validation = "held_out_prefix"
val_split = 0.0
genres_file = "data/genres/x.jsonl"
val_max_windows = 0
test_max_windows = 0
windows = "full"
ranker_split = 0.0

[model]
embed_dim = 64
num_layers = 2
dropout = 0.1
scale_attention = false
init = "v1"
features = []

[train]
optimizer = "sgd"
lr = 0.05
weight_decay = 1e-3
batch_size = 32
epochs = 40
eval_every_targets = 1000
min_checks = 20
patience = 10
augment_mask = 0.0
augment_crop = 0
augment_reorder = 0.0
objective = "last_position"
softmax = "full"
sampled_negatives = 0
negative_power = 0.0
compile = false
target_songs = 1
target_decay = 1.0
predict_steps = 1
predict_decay = 1.0
predict_songs = 1
predict_songs_decay = 1.0
"""


def test_loads_values(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("data_seed = 42\ntrain_seeds = [1, 2, 3]\n" + DATA)
    cfg = load_config(path)
    assert cfg.data_seed == 42 and cfg.train_seeds == [1, 2, 3] and cfg.data.context_length == 10


def test_misspelled_key_raises(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("data_seed = 42\ntrain_seeds = [1, 2, 3]\n" + DATA.replace("min_freq", "min_frq"))
    with pytest.raises(TypeError):
        load_config(path)


def test_missing_key_raises(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(DATA)  # no seeds
    with pytest.raises(TypeError):
        load_config(path)


def test_invalid_choice_raises(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("data_seed = 42\ntrain_seeds = [1, 2, 3]\n" + DATA.replace('"track_name"', '"track-uri"'))
    with pytest.raises(ValueError):
        load_config(path)


def test_val_split_must_match_validation_mode(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("data_seed = 42\ntrain_seeds = [1, 2, 3]\n" + DATA.replace("val_split = 0.0", "val_split = 0.1"))
    with pytest.raises(ValueError):  # held_out_prefix with a nonzero val_split
        load_config(path)


def test_unknown_feature_raises(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("data_seed = 42\ntrain_seeds = [1]\n" + DATA.replace("features = []", 'features = ["mood"]'))
    with pytest.raises(ValueError):
        load_config(path)


def test_features_need_track_uri(tmp_path):
    path = tmp_path / "c.toml"  # DATA uses song_key = "track_name"
    path.write_text("data_seed = 42\ntrain_seeds = [1]\n" + DATA.replace("features = []", 'features = ["artist"]'))
    with pytest.raises(ValueError):
        load_config(path)


def test_every_position_with_augmentation_loads(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("data_seed = 42\ntrain_seeds = [1]\n" + DATA.replace('"last_position"', '"every_position"')
                    .replace("augment_mask = 0.0", "augment_mask = 0.2"))
    cfg = load_config(path)
    assert cfg.train.objective == "every_position" and cfg.train.augmenting


def test_input_length_must_be_at_least_the_window_length():
    from recsys.config import DataConfig
    settings = dict(folder="data/mpd", max_playlists=10, min_playlist_len=4, min_freq=2, song_key="track_uri",
                    vocab_from="train", context_length=10, test_split=0.1, validation="separate_playlists",
                    val_size=0, val_split=0.1, genres_file="g.jsonl", val_max_windows=0, ranker_split=0.0,
                    test_max_windows=0, windows="full")
    DataConfig(**settings, input_length=20)  # fine
    with pytest.raises(ValueError, match="input_length"):
        DataConfig(**settings, input_length=5)


def test_any_length_windows_need_input_length_equal_to_context_length():
    from recsys.config import DataConfig
    settings = dict(folder="d", max_playlists=10, min_playlist_len=4, min_freq=1, song_key="track_uri",
                    vocab_from="train", context_length=10, test_split=0.1, validation="separate_playlists",
                    val_size=0, val_split=0.1, genres_file="g.jsonl", val_max_windows=0, ranker_split=0.0,
                    test_max_windows=0)
    DataConfig(**settings, input_length=10, windows="any_length")  # fine
    with pytest.raises(ValueError, match="input_length must equal"):
        DataConfig(**settings, input_length=20, windows="any_length")
    with pytest.raises(ValueError, match="windows"):
        DataConfig(**settings, input_length=10, windows="some")


def test_unknown_optimizer_raises_when_the_config_loads(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("data_seed = 42\ntrain_seeds = [1]\n" + DATA.replace('optimizer = "sgd"', 'optimizer = "adamW"'))
    with pytest.raises(ValueError, match="optimizer"):
        load_config(path)


@pytest.mark.parametrize("old, new", [("test_split = 0.1", "test_split = 1.0"),
                                      ("test_split = 0.1", "test_split = -0.1"),
                                      ("ranker_split = 0.0", "ranker_split = 1.0")])
def test_split_fractions_must_be_in_range(tmp_path, old, new):
    path = tmp_path / "c.toml"
    path.write_text("data_seed = 42\ntrain_seeds = [1]\n" + DATA.replace(old, new))
    with pytest.raises(ValueError, match="split"):
        load_config(path)


def test_held_out_and_validation_must_leave_training_playlists():
    from recsys.config import DataConfig
    settings = dict(folder="d", max_playlists=10, min_playlist_len=4, min_freq=1, song_key="track_uri",
                    vocab_from="train", context_length=10, input_length=10, validation="separate_playlists",
                    val_size=0, genres_file="g.jsonl", val_max_windows=0, ranker_split=0.0, test_max_windows=0,
                    windows="full")
    DataConfig(**settings, test_split=0.1, val_split=0.1)  # fine
    with pytest.raises(ValueError, match="left to train on"):
        DataConfig(**settings, test_split=0.5, val_split=0.5)
