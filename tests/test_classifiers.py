import torch
import torch.nn.functional as F
from torch import nn

from brainmarks.classifiers import ClassifierGrid, LinearClassifier, create_classifier


def test_linear_classifier_applies_batchnorm_2d():
    torch.manual_seed(0)
    clf = LinearClassifier(in_dim=8, out_dim=3, norm=True)
    x = torch.randn(16, 8) * 5.0 + 10.0

    expected_norm = nn.BatchNorm1d(8, affine=False)
    expected = clf.linear(expected_norm(x))

    clf.train()
    out = clf(x)

    assert torch.allclose(out, expected)
    assert not torch.allclose(out, clf.linear(x))
    assert clf.norm.num_batches_tracked.item() == 1
    assert torch.allclose(clf.norm.running_mean, expected_norm.running_mean)
    assert torch.allclose(clf.norm.running_var, expected_norm.running_var)


def test_linear_classifier_applies_batchnorm_3d():
    torch.manual_seed(1)
    clf = LinearClassifier(in_dim=6, out_dim=4, norm=True)
    x = torch.randn(12, 5, 6) * 4.0 - 7.0

    pooled = x.mean(dim=1)
    expected_norm = nn.BatchNorm1d(6, affine=False)
    expected = clf.linear(expected_norm(pooled))

    clf.train()
    out = clf(x)

    assert torch.allclose(out, expected)
    assert not torch.allclose(out, clf.linear(pooled))
    assert clf.norm.num_batches_tracked.item() == 1


def test_linear_classifier_eval_uses_running_stats_and_allows_single_sample():
    torch.manual_seed(2)
    clf = LinearClassifier(in_dim=4, out_dim=2, norm=True)
    train_x = torch.randn(32, 4) * 3.0 + 8.0

    clf.train()
    _ = clf(train_x)
    assert clf.norm.num_batches_tracked.item() == 1
    assert not torch.allclose(clf.norm.running_mean, torch.zeros_like(clf.norm.running_mean))

    clf.eval()
    single_2d = torch.randn(1, 4) * 3.0 + 8.0
    out_2d = clf(single_2d)
    expected_2d = clf.linear(
        F.batch_norm(
            single_2d,
            clf.norm.running_mean,
            clf.norm.running_var,
            training=False,
            eps=clf.norm.eps,
        )
    )
    assert torch.allclose(out_2d, expected_2d)
    assert not torch.allclose(out_2d, clf.linear(single_2d))

    single_3d = torch.randn(1, 7, 4) * 3.0 + 8.0
    out_3d = clf(single_3d)
    expected_3d = clf.linear(
        F.batch_norm(
            single_3d.mean(dim=1),
            clf.norm.running_mean,
            clf.norm.running_var,
            training=False,
            eps=clf.norm.eps,
        )
    )
    assert torch.allclose(out_3d, expected_3d)
    assert not torch.allclose(out_3d, clf.linear(single_3d.mean(dim=1)))


def test_linear_classifier_norm_false_skips_batchnorm():
    torch.manual_seed(3)
    clf = LinearClassifier(in_dim=5, out_dim=2, norm=False)
    assert clf.norm is None

    x_2d = torch.randn(8, 5) * 3.0 + 5.0
    assert torch.allclose(clf(x_2d), clf.linear(x_2d))

    x_3d = torch.randn(8, 3, 5) * 3.0 + 5.0
    assert torch.allclose(clf(x_3d), clf.linear(x_3d.mean(dim=1)))


def test_create_classifier_and_grid_apply_linear_norm():
    torch.manual_seed(4)
    clf = create_classifier("linear", in_dim=6, out_dim=2, norm=True)

    class DummyBackbone(nn.Module):
        def forward(self, x):
            return x, x, x

    grid = ClassifierGrid(DummyBackbone(), representation="cls", classifiers={(1e-3, 0.0): clf})
    x = torch.randn(10, 6) * 4.0 + 6.0

    grid.train()
    logits = grid(x)
    assert logits.shape == (10, 2, 1)
    assert clf.norm.num_batches_tracked.item() == 1
