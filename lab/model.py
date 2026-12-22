"""Signal processing and surface estimation for the local lab."""
import types
import sys
import numpy as np
from .config import DATA, STUDY_CODE


def synthetic():
    """Deterministic correlated toy signals for a small, offline smoke test."""
    rng = np.random.default_rng(407)
    y = np.tile([0, 1], 20)
    blocks = []
    for label in y:
        factors = rng.normal(size=(80, 4)).cumsum(0)
        factors = (factors - factors.mean(0)) / factors.std(0)
        x = factors[:, np.arange(20) % 4] + rng.normal(size=(80, 20))
        x[:, 0] += .5 * label * factors[:, 1]
        blocks.append(x)
    return blocks, y


def public_scans(update):
    from nilearn.datasets import fetch_adhd
    from nilearn.decomposition import CanICA
    from nilearn.maskers import NiftiMapsMasker
    update(2, "Fetching 40 preprocessed scans · see the run log for downloads")
    try:
        ds = fetch_adhd(n_subjects=40, data_dir=str(DATA / "nilearn"))
    except OSError as exc:
        raise OSError("Nilearn could not retrieve valid ADHD-40 archives. Choose public derivatives for a new experiment or use the verified historical checkpoint.") from exc
    field = next(k for k in ds.phenotypic.dtype.names if k.lower() == "adhd")
    y = np.asarray(ds.phenotypic[field], dtype=int)
    if len(y) != 40 or set(y) != {0, 1}:
        raise ValueError("Unexpected ADHD-200 labels. Check the dataset version.")
    update(6, "Estimating 20 spatial components with CanICA")
    opts = dict(standardize=True, t_r=2.5, low_pass=.1, high_pass=.01,
                smoothing_fwhm=6)
    ica = CanICA(n_components=20, mask_strategy="background", n_jobs=1,
                 n_init=30, do_cca=True, random_state=0, **opts).fit(ds.func)
    maps = ica.masker_.inverse_transform(ica.components_)
    masker = NiftiMapsMasker(maps_img=maps, detrend=True, **opts).fit()
    b = []
    for i, (scan, conf) in enumerate(zip(ds.func, ds.confounds)):
        update(8+i//5, f"Extracting signals · scan {i+1} of 40")
        b.append(masker.transform(scan, confounds=conf))
    return b, y


def lowpass(x, c):
    n = len(x)
    keep = max(1, int((np.ceil if c["cohort"] == 226 else np.floor)(n * c["cutoff"])))
    if c["cohort"] == 40:
        out = x.copy()
        for col in range(x.shape[1]):
            spec = np.fft.rfft(x[:, col])
            spec[keep:] = 0
            out[:, col] = np.fft.irfft(spec, n=n)
        return out
    spec = np.fft.rfft(x, axis=0)
    spec[keep:] = 0
    return np.fft.irfft(spec, n=n, axis=0)


def embed(b, c, update, *, curve=None, observe=None):
    from umap import UMAP
    update(17, "Filtering each regional signal")
    filtered = [lowpass(x, c) for x in b]
    # Explicit reference curve is optional; existing runs keep their original behavior.
    if curve is not None and c["distance"] != 0.1:
        raise ValueError("The v1 reference curve is defined only for min_dist=0.1, spread=1.0.")
    kwargs = {} if curve is None else {"a": curve[0], "b": curve[1]}
    model = UMAP(n_neighbors=c["neighbors"], min_dist=c["distance"],
                 random_state=c["seed"], n_components=2, n_jobs=1, **kwargs)
    if observe is not None:
        observe("filtered", np.vstack(filtered))
    update(20, "Fitting a shared UMAP · first run compiles numerical kernels")
    if c["cohort"] == 40:
        model.fit(np.vstack(filtered))
        embedding = []
        for i, x in enumerate(filtered):
            update(24+i//5, f"Projecting subject {i+1} of 40")
            embedding.append(model.transform(x))
    else:
        emb = model.fit_transform(np.vstack(filtered))
        embedding = np.split(emb, np.cumsum(list(map(len, b)))[:-1])
    if observe is not None:
        observe("curve", np.asarray([model._a, model._b], dtype=np.float64))
        observe("graph_indices", model.graph_.indices)
        observe("graph_indptr", model.graph_.indptr)
        observe("graph_weights", model.graph_.data)
        observe("training_embedding", model.embedding_)
    return embedding, [lowpass(x, c) for x in embedding]


def original_modules(n):
    # Execute only the exact reviewed local source bytes, never import from a
    # user-supplied search directory or a stale bytecode cache.
    import hashlib
    modules = []
    for name in ("PDE_FIND", "core40" if n == 40 else "corenyu"):
        path = DATA / "engine" / (name + ".py")
        src = path.read_bytes()
        if hashlib.sha256(src).hexdigest() != STUDY_CODE[path.name]:
            raise ValueError("Local solver checksum mismatch.")
        mod = types.ModuleType(name)
        mod.__file__ = str(path)
        sys.modules[name] = mod
        exec(compile(src, path.name, "exec"), mod.__dict__)
        modules.append(mod)
    return modules


def grid(z):
    from xgboost import XGBRegressor
    n = len(z)
    x, t = z[:, 0], np.arange(n)
    dx = float(x.max() - x.min()) / n
    if dx <= 0:
        raise ValueError("Constant first embedding coordinate. Change the embedding settings.")
    model = XGBRegressor(n_jobs=1, random_state=0)
    model.fit(np.column_stack([x, t]), z[:, 1])
    q = np.column_stack([np.repeat(x.min() + t * dx, n), np.tile(t, n)])
    return model.predict(q).reshape(n, n).astype(float), dx


def independent_fit(surface, dx):
    """Local polynomial derivatives and a thresholded ridge path in six terms."""
    from scipy.signal import savgol_filter
    width = max(3, len(surface) // 10)
    inside = np.s_[width:-width, width:-width]

    def diff(axis, degree, delta):
        return savgol_filter(surface, 2*width+1, 5, deriv=degree,
                             delta=delta, axis=axis)[inside].ravel()
    u = surface[inside].ravel()
    ux, uxx = diff(0, 1, dx), diff(0, 2, dx)
    y = diff(1, 1, 1.)
    a = np.column_stack((np.ones(len(u)), u, ux, u*ux, uxx, u*uxx))
    order = np.random.default_rng(0).permutation(len(y))
    train, test = np.split(order, [int(.9*len(y))])
    scale = np.maximum(np.linalg.norm(a[train], ord=1, axis=0), 1e-14)
    x = a / scale
    gram, rhs = x[train].T @ x[train], x[train].T @ y[train]
    penalty = .001 * np.mean(y[test] ** 2)
    best, score = np.zeros(6), np.mean(y[test] ** 2)
    active = np.arange(6)
    while len(active):
        sub = gram[np.ix_(active, active)]
        w = np.linalg.solve(sub + 1e-5*np.eye(len(active)), rhs[active])
        fit = np.linalg.lstsq(x[train][:, active], y[train], rcond=None)[0]
        loss = np.mean((x[test][:, active] @ fit - y[test])**2) + penalty*len(active)
        if loss < score:
            best = np.zeros(6)
            best[active] = fit / scale[active]
            score = loss
        active = np.delete(active, np.argmin(np.abs(w)))
    return best


def surfaces(zs, n, verified, folder, update, *, observe=None):
    weights, desc, rows, tiles = [], [], [], []
    if verified:
        pf, engine = original_modules(n)
    for i, z in enumerate(zs):
        update(33 + int(46*i/n), f"Fitting XGBoost and PDE · subject {i+1} of {n}")
        if verified and n == 40:
            ss, dx = engine.create_u(engine.train_umodels([z]), [z])
            w, names = engine.gen_pdes(ss, dx)
            weights.append(w[0])
            desc.append(names[0])
            s = np.asarray(ss[0]).real
        else:
            s, dx = grid(z)
            if verified:
                y, x = engine.system(s, dx)
                w = pf.TrainSTRidge(x, y, 1e-5, .1, split=.9, normalize=1,
                                    STR_iters=200, maxit=200)
                rows.append(w.real.ravel())
            else:
                rows.append(independent_fit(s, dx))
        if observe is not None:
            observe(s, dx)
        idx = np.linspace(0, len(s)-1, 32).astype(int)
        tiles.append(s[np.ix_(idx, idx)])
    if verified and n == 40:
        df = engine.extract_pdes(weights, desc, str(folder / "solver.csv"))
        names = ["constant", "u", "u_{x}", "uu_{x}", "u_{xx}", "uu_{xx}"]
        if not set(names).intersection(df.columns):
            raise ValueError("The local solver returned an unrecognized coefficient table.")
        rows = df.reindex(columns=names, fill_value=0).to_numpy()
    return np.asarray(rows, dtype=float), np.asarray(tiles)
