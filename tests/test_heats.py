import pytest

torch = pytest.importorskip("torch")

from vistakg.heats import Config, Extractor, Labels, Predictor, Vision, evaluate, train
from vistakg.heats.data import offsets
from vistakg.heats.model import calibrate, cone, expmap, hierarchy, logmap


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture
def unit():
    return dict(id="a", text="林舟参与春季展览", entities=[
        dict(text="林舟", start=0, end=2, type="PER"),
        dict(text="春季展览", start=4, end=8, type="EVT")],
        relations=[dict(head=0, tail=1, type="参与")])


def test_lorentz_hierarchy():
    v = torch.tensor([[0., 0.], [0.7, 0.], [1.3, 0.]], requires_grad=True)
    x = expmap(v)
    torch.testing.assert_close(logmap(x), v)
    assert cone(x[1], x[2], 0.7) == 0
    assert cone(x[2], x[1], 0.7) > 0
    words, pictures = x[[2, 0]][None], x[[1, 0]][None]
    valid = torch.tensor([[True, False]])
    loss = hierarchy(words, pictures, valid, Config.tiny())
    torch.testing.assert_close(loss, cone(x[2], x[1], 0.7))
    assert hierarchy(words, pictures, ~valid, Config.tiny()) == 0
    loss.backward()
    assert v.grad.isfinite().all()


def test_transfer_direction_stop_gradient_and_masks():
    e = torch.full((1, 3, 3, 2), -8.0)
    e[0, 0, 0, 0] = e[0, 1, 1, 1] = 8
    r = torch.zeros(1, 3, 3, 1, requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    priors = torch.tensor([[[1.], [0.]], [[0.], [1.]]])
    ce, cr = calibrate(e.requires_grad_(), r, mask[:, :, None] & mask[:, None], priors, .1, .05)
    assert cr[0, 0, 1] > 0 > cr[0, 1, 0]
    assert ce[0, 1, 0].sigmoid().sum() == 0
    assert cr[0, :, 2].sigmoid().sum() == 0
    ce.sum().backward()
    assert r.grad is None


def test_nested_spans_and_strict_metrics(unit):
    labels, priors = Labels.estimate([unit], domain=True)
    torch.testing.assert_close(priors.sum(-1).clamp_min(1), torch.ones(2, 7))
    bounds = offsets(unit)
    e, r = labels.targets([unit], [bounds], "cpu")
    e[0, 4, 5, labels.entities.index("EVT")] = 1
    result = labels.decode(unit, bounds, e[0] * 8 - 4, r[0] * 8 - 4)
    assert len(result["relations"]) == 2
    report = evaluate(lambda _: [result], [unit])
    assert report["quintuple"]["precision"] == .5
    assert report["entity"]["f1"] == .8
    assert offsets({"text": "New York", "tokens": ["New", "York"]}) == [(0, 3), (4, 8)]


def test_mixed_image_batch_gradients_and_checkpoint(unit, tmp_path):
    labels, prior = Labels.estimate([unit], domain=False)
    cfg = Config.tiny(vision_dim=8, image_dropout=0)
    model = Extractor(cfg, labels, prior)
    paired = dict(unit, vision={"global": [0.1] * 8, "regions": [
        dict(phrase="展览", feature=[0.2] * 8)]})
    batch = [unit, paired]
    predictions, mask, bounds = model(batch)
    loss = model.model.loss(predictions, labels.targets(batch, bounds, "cpu"), mask)
    loss.backward()
    assert model.model.image_projection.proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    model.eval()
    assert not torch.equal(*model(batch)[0][0].unbind())
    without = model([unit])[0][0][0]
    padded = model([unit, {"text": unit["text"] + "的开幕式"}])[0][0][0]
    torch.testing.assert_close(without, padded[:8, :8], atol=1e-5, rtol=1e-5)
    ckpt = tmp_path / "model.pt"
    history = list(train(batch, [unit], ckpt, cfg, epochs=1, domain=False))
    assert history[0]["loss"] > 0
    assert Predictor(ckpt).predict(unit)["id"] == "a"


def test_box_pair_sorting_and_image_root(tmp_path):
    image = pytest.importorskip("PIL.Image")
    reader = Vision.__new__(Vision)
    reader.root = tmp_path
    reader.max_regions = 1
    reader.min_score = 0.3
    boxes = [dict(phrase="小框", box=[1, 1, 2, 2], score=1.),
             dict(phrase="画", box=[1, 2, 6, 8], score=.5),
             dict(phrase="画框", box=[0, 2, 12, 10], score=.7)]
    crops = reader._crops(dict(boxes=boxes), image.new("RGB", (10, 10)))
    assert len(crops) == 1 and crops[0][0]["phrase"] == "画框"
    assert crops[0][1].size == (10, 8)
    assert reader({"image": "https://example.org/photo.png"}).get("vision") is None
    with pytest.raises(ValueError):
        reader(dict(image_file="../outside.png"))
