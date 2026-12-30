import json

import numpy as np
import pytest
import torch

from predict import frames_to_notes, notes_to_tab
from tabs.data import (
    N_BINS,
    SR,
    augment,
    compute_features,
    has_guitar,
    move_up_the_neck,
    read_labels,
    remove_capo,
    split_by_player,
)
from tabs.metrics import count, summarise
from tabs.models import TabNet, one_string_per_pitch, predict_clip


def test_labels_put_the_note_on_the_right_string(tmp_path):
    f = tmp_path / "a.jams"
    f.write_text(json.dumps({"annotations": [{
        "namespace": "note_midi", "annotation_metadata": {"data_source": "1"},
        "data": [{"time": 0.0, "duration": 0.1, "value": 48.02}]}]}))   # C = A string, fret 3
    y, plucks = read_labels(f, 20)
    assert plucks[:, 1].tolist() == [1, 1] + [0] * 18 and plucks.sum() == 2
    assert y[0].tolist() == [0, 4, 0, 0, 0, 0]
    assert y[10].sum() == 0


def test_spectrogram_peak_is_at_the_played_pitch():
    t = np.arange(SR) / SR
    x = compute_features(np.sin(2 * np.pi * 220 * t).astype(np.float32))   # A3 = 21 semitones over C2
    assert x.shape[1] == N_BINS and x[20].argmax() == 42


def test_right_note_on_wrong_string():
    true, pred = np.zeros((4, 6), int), np.zeros((4, 6), int)
    true[:, 5] = 1                     # open high e
    pred[:, 4] = 6                     # same pitch: B string, fret 5
    s = summarise([count(pred, true)])
    assert s == {"note_f1": 1.0, "tab_f1": 0.0, "string_jumps": 0.0}
    pred[2:] = true[2:]                # now it hops strings once, in 3 transitions
    assert summarise([count(pred, true)])["string_jumps"] == pytest.approx(1 / 3, abs=1e-4)


def test_players_are_never_shared():
    clips = [{"player": p} for p in range(6) for _ in range(2)]
    sets = [{c["player"] for c in part} for part in split_by_player(clips, 5)]
    assert sets == [{1, 2, 3, 4}, {0}, {5}]


@pytest.mark.parametrize("context", ["none", "alone", "transformer"])
@pytest.mark.parametrize("frames", [30, 200, 431])
def test_every_frame_gets_a_prediction(context, frames):
    model = TabNet(context)
    x = np.random.rand(frames, N_BINS).astype(np.float32)
    assert model(torch.from_numpy(x)[None]).shape == (1, frames, 6, 21)
    assert predict_clip(model, x).shape == (frames, 6)


def test_window_stitching_matches_one_big_pass():
    model = TabNet("none").eval()
    x = np.random.rand(431, N_BINS).astype(np.float32)
    whole = model(torch.from_numpy(x)[None])[0].argmax(-1).numpy()
    assert (predict_clip(model, x) == whole).all()


def test_tab_text():
    pred = np.zeros((20, 6), int)
    pred[2:10, 0], pred[2:10, 1] = 4, 11         # low E fret 3, A fret 10
    tab = notes_to_tab(frames_to_notes(pred))
    assert "E|3--|" in tab and "A|10-|" in tab


def test_capo_and_tuning_are_corrected():
    def peak(hz, capo=0):
        tone = np.sin(2 * np.pi * hz * np.arange(SR) / SR).astype(np.float32)
        return remove_capo(compute_features(tone), capo)[20].argmax()
    semitone = 2 ** (1 / 12)
    assert peak(220 * semitone**3, capo=3) == 42      # capo on fret 3
    assert peak(220 * semitone**-0.2) == 42           # guitar tuned 20 cents flat


def test_augment_keeps_shape_and_range():
    x = np.random.rand(200, N_BINS).astype(np.float32)
    y = augment(x, np.random.default_rng(0))
    assert y.shape == x.shape and y.dtype == np.float32
    assert 0 <= y.min() and y.max() <= 1 and not np.allclose(x, y)


def test_models_can_vote():
    model = TabNet("transformer")
    x = np.random.rand(250, N_BINS).astype(np.float32)
    assert (predict_clip([model, model], x) == predict_clip(model, x)).all()


def test_moving_up_the_neck_moves_sound_and_labels_together():
    x = np.zeros((10, N_BINS), np.float32)
    x[:, 56] = 1                                      # E3: bin 32 is E2, one octave is 24 bins
    y = np.zeros((10, 6), int)
    y[:, 2] = 3                                       # D string, fret 2
    for seed in range(20):
        x2, y2 = move_up_the_neck(x, y, np.random.default_rng(seed))
        assert x2[0].argmax() - 56 == 2 * (y2[0, 2] - 3) and y2[:, [0, 1, 3, 4, 5]].sum() == 0
    y[:, 5] = 20                                      # already at the last fret: nothing may move
    assert (move_up_the_neck(x, y, np.random.default_rng(1))[1] == y).all()


def test_a_ringing_string_can_be_plucked_again():
    from predict import split_at_plucks
    from tabs.data import FRAME_SEC as F
    plucks = np.zeros((60, 6))
    plucks[[10, 11, 30, 31], 2] = 0.9, 0.8, 0.9, 0.7
    notes, sure = split_at_plucks([(10 * F, 50 * F, 2, 3), (10 * F, 50 * F, 4, 0)], plucks)
    assert [(round(a / F), round(b / F), s) for a, b, s, _ in notes] == [(10, 30, 2), (10, 50, 4), (30, 50, 2)]
    assert len(sure) == 2


def test_model_with_plucks_answers_both_questions():
    from tabs.models import predict_all
    x = np.random.rand(250, N_BINS).astype(np.float32)
    frets, plucks = predict_all(TabNet("transformer", plucks=True), x)
    assert frets.shape == plucks.shape == (250, 6) and 0 <= plucks.min() <= plucks.max() <= 1
    assert predict_all(TabNet("transformer"), x)[1] is None


def test_control_network_has_the_same_size_but_no_context():
    alone, transformer = TabNet("alone").eval(), TabNet("transformer").eval()
    size = lambda model: sum(p.numel() for p in model.parameters())
    assert size(alone) == size(transformer)
    x = torch.rand(1, 100, N_BINS)
    changed = x.clone()
    changed[:, 50:] = torch.rand(1, 50, N_BINS)
    with torch.no_grad():       # frame 20 is too far from frame 50 for the CNN to notice
        assert torch.allclose(alone(x)[0, 20], alone(changed)[0, 20], atol=1e-5)
        assert not torch.allclose(transformer(x)[0, 20], transformer(changed)[0, 20], atol=1e-5)


def test_one_pitch_is_written_on_one_string():
    chances = torch.zeros(1, 6, 21)
    chances[0, :4, 0] = 1                              # the four low strings are silent
    chances[0, 4, 6], chances[0, 5, 1] = 0.6, 0.9      # E4 on fret 5 of B, and on the open high e
    assert one_string_per_pitch(chances).tolist() == [[0, 0, 0, 0, 0, 1]]
    chances[0, 5, 1], chances[0, 5, 4] = 0, 0.9        # another pitch: both stay
    assert one_string_per_pitch(chances).tolist() == [[0, 0, 0, 0, 6, 4]]


def test_silence_and_noise_are_not_a_guitar():
    noise = np.random.default_rng(0).normal(0, 0.1, 3 * SR).astype(np.float32)
    note = (0.3 * np.sin(2 * np.pi * 220 * np.arange(3 * SR) / SR)).astype(np.float32)
    assert not has_guitar(np.zeros(3 * SR, dtype=np.float32))
    assert not has_guitar(noise)
    assert has_guitar(note + 0.01 * noise)
