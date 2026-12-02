"""One origin uses one monthly snapshot throughout its encoder and forecast labels."""
import numpy as np

COMPONENTS = [2, 3, 4, 5, 6, 7]


def sample(data, origin, cfg, *, labels=True):
    length = cfg["lookback"]
    end = origin + 31 if labels else origin
    cube = data["cube"][data["months"][origin], origin-length:end]
    if cfg["groups"] == "total":
        cube = cube.sum(1, keepdims=True)
    elif cfg["groups"] == "coarse":
        cube = np.stack([cube[:, 0], cube[:, 1:5].sum(1), cube[:, 5:].sum(1)], axis=1)
    if cfg["hierarchy"]:
        cube = np.concatenate((cube, cube.sum(1, keepdims=True)), axis=1)
    target = cube[:, :, COMPONENTS if cfg["business"] else [0, 1]]
    if cfg["side"] != "both":
        target = target[:, :, [int(cfg["side"] == "redeem")]]
    past = cube[:length]
    hist = target[:length]
    # The safety floor is origin-local and stabilizes sparse/new groups.
    scale = np.maximum(hist.mean(0), np.maximum(hist.mean((0, 1)) * 0.03, 1))
    normalized = hist / scale
    recent = hist[-28:]
    periodic = np.stack([np.median(recent[::-1][(6-t) % 7::7], axis=0) for t in range(31)])
    base = periodic / scale if cfg["residual"] else np.ones_like(periodic)
    inputs = [normalized]
    if cfg["full"]:
        counts = np.maximum(1, past[:, :, 8:9])
        amounts = np.concatenate([past, past[:, :, :2] / counts, past[:, :, 9:12] / counts], axis=-1)
        inputs.append(np.log1p(amounts) / 15)
        lag = np.maximum(np.arange(length) - 7, 0)
        roll = np.stack([normalized[max(0,t-6):t+1].mean(0) for t in range(length)])
        inputs.extend([normalized[lag], roll, normalized - roll])
        macro = data["macro"][origin-length:origin, None]
        inputs.append(np.broadcast_to(macro, (length, cube.shape[1], macro.shape[-1])) / 10)
    x = np.concatenate(inputs, -1)
    calendar = data["known"][origin:origin+31]
    if len(calendar) == 30:  # September deployment needs only 30 outputs.
        calendar = np.concatenate([calendar, calendar[-1:]])
    z = np.broadcast_to(calendar[:, None], (31, cube.shape[1], calendar.shape[-1]))
    y = np.zeros_like(base)
    observed = target[length:]
    y[:len(observed)] = observed / scale
    return tuple(np.ascontiguousarray(a, dtype=np.float32) for a in
                 (x.swapaxes(0, 1), z.swapaxes(0, 1), base.swapaxes(0, 1),
                  scale[:, None], y.swapaxes(0, 1)))
