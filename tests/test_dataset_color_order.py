import importlib
import sys
import types
from types import SimpleNamespace

import pytest


def _has_real_runtime() -> bool:
    try:
        import numpy as np

        if not hasattr(np, "ndarray"):
            return False
        import cv2  # noqa: F401
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        import yacs  # noqa: F401

        return True
    except Exception:
        return False


class _FakeArray:
    """Minimal pure-Python 2D/3D/1D array supporting the subset used by Dataset."""

    def __init__(self, data):
        if isinstance(data, _FakeArray):
            data = data._copy_data()
        self.data = data

    def _copy_data(self):
        if isinstance(self.data, list):
            return [
                _FakeArray(x)._copy_data() if isinstance(x, list) else x
                for x in self.data
            ]
        return self.data

    def copy(self):
        return _FakeArray(self._copy_data())

    def astype(self, _dtype):
        def _cast(x):
            if isinstance(x, list):
                return [_cast(v) for v in x]
            return float(x)

        return _FakeArray(_cast(self.data))

    @property
    def shape(self):
        dims = []
        cur = self.data
        while isinstance(cur, list):
            dims.append(len(cur))
            cur = cur[0] if cur else []
        return tuple(dims)

    def max(self):
        def _flat(x):
            if isinstance(x, list):
                for v in x:
                    yield from _flat(v)
            else:
                yield x

        return max(_flat(self.data))

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        for item in self.data:
            yield _FakeArray(item) if isinstance(item, list) else item

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            return self._get_tuple(self.data, idx)
        res = self.data[idx]
        return _FakeArray(res) if isinstance(res, list) else res

    def _get_tuple(self, cur, idx):
        if not idx:
            return _FakeArray(cur) if isinstance(cur, list) else cur
        head, *tail = idx
        if isinstance(head, slice):
            sliced = cur[head]
            if not tail:
                return _FakeArray(sliced)
            return _FakeArray(
                [
                    self._get_tuple(el, tuple(tail)).data
                    if isinstance(self._get_tuple(el, tuple(tail)), _FakeArray)
                    else self._get_tuple(el, tuple(tail))
                    for el in sliced
                ]
            )
        return self._get_tuple(cur[head], tuple(tail))

    def __setitem__(self, idx, value):
        if isinstance(idx, tuple):
            val = value.data if isinstance(value, _FakeArray) else value
            self._set_tuple(self.data, idx, val)
        else:
            self.data[idx] = value.data if isinstance(value, _FakeArray) else value

    def _set_tuple(self, cur, idx, value):
        head, *tail = idx
        if not tail:
            if isinstance(head, slice):
                cur[head] = value
            else:
                cur[head] = value
            return
        if isinstance(head, slice):
            indices = range(*head.indices(len(cur)))
            for i in indices:
                sub_val = (
                    value[i]
                    if isinstance(value, list) and len(value) == len(cur)
                    else value
                )
                self._set_tuple(cur[i], tuple(tail), sub_val)
        else:
            self._set_tuple(cur[head], tuple(tail), value)

    def _binop(self, other, fn):
        other_val = other.data if isinstance(other, _FakeArray) else other

        def _apply(a, b):
            if isinstance(a, list):
                if isinstance(b, list):
                    return [_apply(x, y) for x, y in zip(a, b)]
                return [_apply(x, b) for x in a]
            return fn(a, b)

        return _FakeArray(_apply(self.data, other_val))

    def __add__(self, other):
        return self._binop(other, lambda a, b: a + b)

    def __sub__(self, other):
        return self._binop(other, lambda a, b: a - b)

    def __truediv__(self, other):
        return self._binop(other, lambda a, b: a / b)

    def __mul__(self, other):
        return self._binop(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self._binop(other, lambda a, b: b * a)


def _install_stubs(monkeypatch):
    """Install lightweight module stubs when heavy ML dependencies are absent."""
    np_mod = types.ModuleType("numpy")
    np_mod.ndarray = _FakeArray
    np_mod.int32 = int
    np_mod.float32 = lambda x: (
        x.astype(float) if isinstance(x, _FakeArray) else float(x)
    )
    np_mod.uint8 = int
    np_mod.pi = 3.141592653589793
    np_mod.array = lambda x, dtype=None: _FakeArray(x)
    np_mod.arange = lambda n, dtype=None: _FakeArray(list(range(n)))
    np_mod.zeros = lambda shape, dtype=None: _FakeArray(
        [[0.0 for _ in range(shape[1])] for _ in range(shape[0])]
        if isinstance(shape, tuple) and len(shape) == 2
        else [0.0 for _ in range(shape)]
    )
    np_mod.ones = lambda shape, dtype=None: _FakeArray(
        [
            [[1.0 for _ in range(shape[2])] for _ in range(shape[1])]
            for _ in range(shape[0])
        ]
        if isinstance(shape, tuple) and len(shape) == 3
        else [1.0 for _ in range(shape)]
    )
    np_mod.bool_ = bool
    np_mod.isscalar = lambda x: isinstance(x, (int, float, bool, complex, str, bytes))
    np_mod.sin = lambda x: 0.0
    np_mod.cos = lambda x: 1.0

    def _transpose(arr, axes):
        assert axes == (2, 0, 1)
        h, w, c = arr.shape
        return _FakeArray(
            [
                [[arr.data[y][x][ch] for x in range(w)] for y in range(h)]
                for ch in range(c)
            ]
        )

    np_mod.transpose = _transpose
    monkeypatch.setitem(sys.modules, "numpy", np_mod)

    cv2_mod = types.ModuleType("cv2")
    cv2_mod.BORDER_CONSTANT = 0
    cv2_mod.INTER_LINEAR = 1
    cv2_mod.INTER_AREA = 3
    cv2_mod.COLOR_BGR2RGB = 4
    cv2_mod.getAffineTransform = lambda src, dst: _FakeArray(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    cv2_mod.warpAffine = lambda img, trans, dsize, **kwargs: _FakeArray(
        [
            [
                img.data[min(y, len(img.data) - 1)][min(x, len(img.data[0]) - 1)][:]
                for x in range(dsize[0])
            ]
            for y in range(dsize[1])
        ]
    )
    cv2_mod.cvtColor = lambda img, code: img[:, :, ::-1]
    cv2_mod.imread = lambda path: None
    cv2_mod.imwrite = lambda path, img: True
    monkeypatch.setitem(sys.modules, "cv2", cv2_mod)

    torch_mod = types.ModuleType("torch")
    torch_utils = types.ModuleType("torch.utils")
    torch_data = types.ModuleType("torch.utils.data")

    class _BaseDataset:
        pass

    class _DataLoader:
        def __init__(self, dataset, **kwargs):
            self.dataset = dataset

        def __iter__(self):
            for idx in range(len(self.dataset)):
                yield self.dataset[idx]

    torch_data.Dataset = _BaseDataset
    torch_data.DataLoader = _DataLoader
    torch_utils.data = torch_data
    torch_mod.utils = torch_utils

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    torch_mod.no_grad = _NoGrad
    torch_mod.device = lambda name: name
    torch_mod.cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.utils", torch_utils)
    monkeypatch.setitem(sys.modules, "torch.utils.data", torch_data)

    pl_mod = types.ModuleType("pytorch_lightning")
    pl_mod.LightningDataModule = object
    pl_mod.LightningModule = object
    monkeypatch.setitem(sys.modules, "pytorch_lightning", pl_mod)

    tv_mod = types.ModuleType("torchvision")
    tv_transforms = types.ModuleType("torchvision.transforms")
    tv_transforms.Normalize = lambda mean, std: lambda x: x
    tv_mod.transforms = tv_transforms
    monkeypatch.setitem(sys.modules, "torchvision", tv_mod)
    monkeypatch.setitem(sys.modules, "torchvision.transforms", tv_transforms)

    yacs_mod = types.ModuleType("yacs")
    yacs_config = types.ModuleType("yacs.config")
    yacs_config.CfgNode = object
    yacs_mod.config = yacs_config
    monkeypatch.setitem(sys.modules, "yacs", yacs_mod)
    monkeypatch.setitem(sys.modules, "yacs.config", yacs_config)

    for mod_name in ("smplx", "trimesh", "pyrender", "detectron2", "detectron2.config"):
        mod = types.ModuleType(mod_name)
        if mod_name == "trimesh":
            mod.Trimesh = lambda *args, **kwargs: SimpleNamespace(export=lambda p: None)
        if mod_name == "detectron2.config":
            mod.LazyConfig = SimpleNamespace(load=lambda p: None)
        monkeypatch.setitem(sys.modules, mod_name, mod)

    skimage_mod = types.ModuleType("skimage")
    skimage_t = types.ModuleType("skimage.transform")
    skimage_t.rotate = lambda x, *a, **kw: x
    skimage_t.resize = lambda x, *a, **kw: x
    skimage_f = types.ModuleType("skimage.filters")
    skimage_f.gaussian = lambda x, *a, **kw: x
    skimage_mod.transform = skimage_t
    skimage_mod.filters = skimage_f
    monkeypatch.setitem(sys.modules, "skimage", skimage_mod)
    monkeypatch.setitem(sys.modules, "skimage.transform", skimage_t)
    monkeypatch.setitem(sys.modules, "skimage.filters", skimage_f)

    # Stub heavy sibling modules imported by mesh_estimator
    utils_det = types.ModuleType("core.utils.utils_detectron2")
    utils_det.DefaultPredictor_Lazy = object
    monkeypatch.setitem(sys.modules, "core.utils.utils_detectron2", utils_det)

    rend_mod = types.ModuleType("core.utils.renderer_pyrd")
    rend_mod.Renderer = lambda **kwargs: SimpleNamespace(
        render_front_view=lambda *a, **kw: None,
        delete=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "core.utils.renderer_pyrd", rend_mod)

    core_utils_mod = types.ModuleType("core.utils")
    core_utils_mod.recursive_to = lambda batch, device: batch
    monkeypatch.setitem(sys.modules, "core.utils", core_utils_mod)

    geom_mod = types.ModuleType("core.utils.geometry")
    geom_mod.batch_rot2aa = lambda x: x
    monkeypatch.setitem(sys.modules, "core.utils.geometry", geom_mod)

    fl_mod = types.ModuleType("core.cam_model.fl_net")
    fl_mod.FLNet = object
    monkeypatch.setitem(sys.modules, "core.cam_model.fl_net", fl_mod)

    for pkg in ("core", "core.datasets"):
        sys.modules.pop(pkg, None)
    for mod in (
        "core.datasets.dataset",
        "core.datasets.utils",
        "core.constants",
        "mesh_estimator",
    ):
        sys.modules.pop(mod, None)


def _install_optional_mesh_stubs(monkeypatch):
    """Stub optional heavy dependencies of mesh_estimator when unavailable."""
    try:
        importlib.import_module("skimage.transform")
        importlib.import_module("skimage.filters")
    except Exception:
        skimage_mod = types.ModuleType("skimage")
        skimage_t = types.ModuleType("skimage.transform")
        skimage_t.rotate = lambda x, *a, **kw: x
        skimage_t.resize = lambda x, *a, **kw: x
        skimage_f = types.ModuleType("skimage.filters")
        skimage_f.gaussian = lambda x, *a, **kw: x
        skimage_mod.transform = skimage_t
        skimage_mod.filters = skimage_f
        monkeypatch.setitem(sys.modules, "skimage", skimage_mod)
        monkeypatch.setitem(sys.modules, "skimage.transform", skimage_t)
        monkeypatch.setitem(sys.modules, "skimage.filters", skimage_f)

    for mod_name in ("smplx", "trimesh", "detectron2", "detectron2.config"):
        try:
            importlib.import_module(mod_name)
        except Exception:
            mod = types.ModuleType(mod_name)
            if mod_name == "trimesh":
                mod.Trimesh = lambda *args, **kwargs: SimpleNamespace(
                    export=lambda p: None
                )
            if mod_name == "detectron2.config":
                mod.LazyConfig = SimpleNamespace(load=lambda p: None)
            monkeypatch.setitem(sys.modules, mod_name, mod)

    importlib.import_module("core.utils")

    optional_submodules = {
        "core.utils.utils_detectron2": ("DefaultPredictor_Lazy", object),
        "core.utils.renderer_pyrd": (
            "Renderer",
            lambda **kwargs: SimpleNamespace(
                render_front_view=lambda *a, **kw: None,
                delete=lambda: None,
            ),
        ),
        "core.utils.geometry": ("batch_rot2aa", lambda x: x),
        "core.cam_model.fl_net": ("FLNet", object),
    }
    for mod_name, (attr_name, attr_val) in optional_submodules.items():
        if mod_name == "core.utils.renderer_pyrd":
            stub_needed = True
        else:
            try:
                importlib.import_module(mod_name)
                stub_needed = False
            except Exception:
                stub_needed = True
        if stub_needed:
            parent_name = mod_name.rsplit(".", 1)[0]
            try:
                importlib.import_module(parent_name)
            except Exception:
                monkeypatch.setitem(
                    sys.modules, parent_name, types.ModuleType(parent_name)
                )
            mod = types.ModuleType(mod_name)
            setattr(mod, attr_name, attr_val)
            monkeypatch.setitem(sys.modules, mod_name, mod)

    sys.modules.pop("mesh_estimator", None)


@pytest.fixture
def env(monkeypatch):
    """Provide imported Dataset, constants, np, cv2, and mesh_estimator."""
    if _has_real_runtime():
        _install_optional_mesh_stubs(monkeypatch)
    else:
        _install_stubs(monkeypatch)

    import cv2
    import numpy as np

    dataset_mod = importlib.import_module("core.datasets.dataset")
    constants_mod = importlib.import_module("core.constants")
    mesh_mod = importlib.import_module("mesh_estimator")
    return SimpleNamespace(
        np=np,
        cv2=cv2,
        Dataset=dataset_mod.Dataset,
        IMAGE_MEAN=constants_mod.IMAGE_MEAN,
        IMAGE_STD=constants_mod.IMAGE_STD,
        mesh_mod=mesh_mod,
    )


def _solid_image(np, h, w, c0, c1, c2):
    return np.array(
        [[[int(c0), int(c1), int(c2)] for _ in range(w)] for _ in range(h)],
        dtype=np.uint8,
    )


def test_dataset_is_bgr_controls_channel_order_before_normalization(env):
    """Dataset must normalize RGB channels in RGB order for both BGR and RGB inputs."""
    np = env.np
    r_val, g_val, b_val = 210, 110, 30
    bbox_center = np.array([[16.0, 16.0]], dtype=np.float32)
    bbox_scale = np.array([[0.05, 0.05]], dtype=np.float32)
    cam_int = np.array(
        [[100.0, 0.0, 16.0], [0.0, 100.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )

    # Default is_bgr=True converts BGR [B, G, R] -> RGB [R, G, B] before normalization
    bgr_img = _solid_image(np, 32, 32, b_val, g_val, r_val)
    ds_bgr = env.Dataset(bgr_img, bbox_center, bbox_scale, cam_int, False, "bgr.jpg")
    patch_from_bgr = ds_bgr[0]["img"]

    # is_bgr=False preserves RGB input [R, G, B] directly for RGB normalization
    rgb_img = _solid_image(np, 32, 32, r_val, g_val, b_val)
    ds_rgb = env.Dataset(
        rgb_img, bbox_center, bbox_scale, cam_int, False, "rgb.jpg", is_bgr=False
    )
    patch_from_rgb = ds_rgb[0]["img"]

    expected = [
        (float(val) - 255.0 * mean) / (255.0 * std)
        for val, mean, std in zip((r_val, g_val, b_val), env.IMAGE_MEAN, env.IMAGE_STD)
    ]

    for ch in range(3):
        assert patch_from_bgr[ch, 0, 0] == pytest.approx(expected[ch], rel=1e-5)
        assert patch_from_bgr[ch, 128, 128] == pytest.approx(expected[ch], rel=1e-5)
        assert patch_from_rgb[ch, 0, 0] == pytest.approx(expected[ch], rel=1e-5)
        assert patch_from_rgb[ch, 128, 128] == pytest.approx(expected[ch], rel=1e-5)


def test_process_image_does_not_revert_rgb_back_to_bgr(env, monkeypatch, tmp_path):
    """HumanMeshEstimator.process_image passes RGB, so Dataset must not flip to BGR."""
    np = env.np
    mesh_mod = env.mesh_mod

    b_val, g_val, r_val = 15, 125, 235
    bgr_img = _solid_image(np, 32, 32, b_val, g_val, r_val)

    monkeypatch.setattr(mesh_mod.cv2, "imread", lambda _path: bgr_img)
    monkeypatch.setattr(mesh_mod.cv2, "imwrite", lambda _path, _img: True)
    monkeypatch.setattr(
        mesh_mod,
        "Renderer",
        lambda **kwargs: SimpleNamespace(
            render_front_view=lambda *a, **kw: None, delete=lambda: None
        ),
    )

    if hasattr(mesh_mod, "trimesh"):
        monkeypatch.setattr(
            mesh_mod.trimesh,
            "Trimesh",
            lambda *args, **kwargs: SimpleNamespace(export=lambda _p: None),
        )

    class _ImmediateLoader:
        def __init__(self, dataset, **kwargs):
            self.dataset = dataset

        def __iter__(self):
            item = self.dataset[0]
            yield {k: [v] for k, v in item.items()}

    monkeypatch.setattr(mesh_mod.torch.utils.data, "DataLoader", _ImmediateLoader)

    captured_imgs = []

    estimator = mesh_mod.HumanMeshEstimator.__new__(mesh_mod.HumanMeshEstimator)
    estimator.device = "cpu"
    estimator.body_model = SimpleNamespace(faces=None)

    class _Tensor:
        def __getitem__(self, _idx):
            return SimpleNamespace(
                cpu=lambda: SimpleNamespace(
                    numpy=lambda: np.array(
                        [[8.0, 8.0, 24.0, 24.0]], dtype=np.float32
                    )
                )
            )

    class _Boxes:
        def __init__(self):
            self.tensor = _Tensor()

    class _Scores:
        def __gt__(self, _other):
            return 1

    class _Classes:
        def __eq__(self, _other):
            return 1

    estimator.detector = lambda _img: {
        "instances": SimpleNamespace(
            pred_classes=_Classes(),
            scores=_Scores(),
            pred_boxes=_Boxes(),
        )
    }
    estimator.get_cam_intrinsics = lambda _img: np.array(
        [[100.0, 0.0, 16.0], [0.0, 100.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )

    def _fake_model(batch):
        captured_imgs.append(batch["img"][0])
        return {}, None, [100.0]

    estimator.model = _fake_model

    class _ZeroVerts:
        def cpu(self):
            return self

        def numpy(self):
            return np.array([[0.0, 0.0, 0.0]])

    class _FakeOutVerts:
        def __getitem__(self, _idx):
            return _ZeroVerts()

        def __add__(self, _other):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.array([[0.0, 0.0, 0.0]])

    estimator.get_output_mesh = lambda _p, _c, _b: (
        _FakeOutVerts(),
        None,
        SimpleNamespace(unsqueeze=lambda _d: 0.0),
    )

    estimator.process_image("dummy.jpg", str(tmp_path), 0)

    assert len(captured_imgs) == 1
    img_tensor = captured_imgs[0]
    expected_r = (float(r_val) - 255.0 * env.IMAGE_MEAN[0]) / (
        255.0 * env.IMAGE_STD[0]
    )
    expected_g = (float(g_val) - 255.0 * env.IMAGE_MEAN[1]) / (
        255.0 * env.IMAGE_STD[1]
    )
    expected_b = (float(b_val) - 255.0 * env.IMAGE_MEAN[2]) / (
        255.0 * env.IMAGE_STD[2]
    )

    assert img_tensor[0, 0, 0] == pytest.approx(expected_r, rel=1e-5)
    assert img_tensor[1, 0, 0] == pytest.approx(expected_g, rel=1e-5)
    assert img_tensor[2, 0, 0] == pytest.approx(expected_b, rel=1e-5)
    assert img_tensor[0, 128, 128] == pytest.approx(expected_r, rel=1e-5)
    assert img_tensor[1, 128, 128] == pytest.approx(expected_g, rel=1e-5)
    assert img_tensor[2, 128, 128] == pytest.approx(expected_b, rel=1e-5)
