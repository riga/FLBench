"""
Federated training with Flower.

Clients identify their hospital via the environment variable FLB_HOSPITAL (or partition-id in simulation mode).
"""

from __future__ import annotations

__all__ = [
    "client_app",
    "server_app",
]

import math
import os
import time

import numpy as np
import rich
import tenseal as ts
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAdam, FedAvg, Result
from opacus import GradSampleModule
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from opacus.data_loader import DPDataLoader
from opacus.optimizers import DPOptimizer
from opacus.validators import ModuleValidator
from rich.console import Console

from flbench._types import Any, Callable, Iterable, Iterator, cast
from flbench.data import CamelyonData, get_patient_ids
from flbench.ml.history import HospitalRound, Round
from flbench.ml.models.cnn import MODEL_TYPE
from flbench.ml.privacy import (
    PatchDataset,
    aggregate_encrypted,
    create_ckks_keys,
    decrypt_state,
    encrypt_state,
    load_ckks_context,
)
from flbench.ml.samplers import build_sampler
from flbench.ml.schedulers import PlateauLRScheduler
from flbench.ml.training import ValidModel, save_checkpoint, setup_devices, train_steps, validate
from flbench.ml.util import (
    build_model,
    build_optimizer,
    config_from_run_config,
    create_checkpoint,
    get_run_name,
    prepare_data,
    summarize_test_accs,
)
from flbench.util import DotDict

console = Console(highlight=False)

# prefix of the keys of scaffold control variates, sent along with the weights in the same array record
SCAFFOLD_PREFIX = "scaffold."

# key of the serialized ckks vector of the weights in array records
CKKS_KEY = "ckks"

# prefix of the keys of the plain weights sent along with the encrypted ones for ckks checks
PLAIN_PREFIX = "plain."


def _split_arrays(arrays: ArrayRecord) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    # model state and scaffold control variates
    state = arrays.to_torch_state_dict()
    model_state = {k: v for k, v in state.items() if not k.startswith(SCAFFOLD_PREFIX)}
    variates = {k.removeprefix(SCAFFOLD_PREFIX): v for k, v in state.items() if k.startswith(SCAFFOLD_PREFIX)}
    return model_state, variates


def _check_privacy(cfg: DotDict[str, Any]) -> None:
    strategy = cfg.federation.strategy

    # scaffold sends control variates from non-private gradients
    if cfg.privacy.dp_epsilon > 0 and strategy not in {"fedavg", "fedprox", "fedadam"}:
        raise ValueError(f"dp-sgd requires strategy fedavg, fedprox or fedadam, got {strategy}")

    # the server only sees encrypted weights, so it cannot run a server optimizer or keep control variates
    if cfg.privacy.ckks and strategy not in {"fedavg", "fedprox"}:
        raise ValueError(f"ckks requires strategy fedavg or fedprox, got {strategy}")


def _ckks_dir() -> str:
    return os.path.join(os.environ["FLB_OUTPUT_DIR"], "ckks")


def _bytes_to_array(data: bytes) -> Array:
    return Array(np.frombuffer(data, dtype=np.uint8))


def _array_to_bytes(array: Array) -> bytes:
    return array.numpy().tobytes()


#
# client
#

client_app = ClientApp()

# per-process state of the clients per hospital id, several in simulations where processes are reused
_clients: dict[int, DotDict[str, Any]] = {}


def _setup_client(context: Context) -> DotDict[str, Any]:
    if "FLB_HOSPITAL" in os.environ:
        hospital_id = int(os.environ["FLB_HOSPITAL"])
    else:
        hospital_id = int(context.node_config["partition-id"])
    if hospital_id in _clients:
        return _clients[hospital_id]

    cfg = config_from_run_config(context.run_config)
    _check_privacy(cfg)

    # load and split data
    _, device, data_generator, _ = setup_devices(cfg.general.seed, use_gpu=True)
    train_data, valid_data, test_data = prepare_data(cfg, [hospital_id], data_generator)

    # weights are always received from the server
    with device:
        model, _ = build_model(cfg)

    _clients[hospital_id] = DotDict(
        cfg=cfg,
        hospital_id=hospital_id,
        device=device,
        model=model,
        loss_fn=torch.nn.CrossEntropyLoss(reduction="none"),
        data={"train": train_data, "valid": valid_data, "test": test_data},
        dp=_setup_dp(cfg, model, train_data) if cfg.privacy.dp_epsilon > 0 else None,
        # clients share the context with the secret key
        ckks_ctx=load_ckks_context(_ckks_dir(), secret=True) if cfg.privacy.ckks else None,
    )

    rich.print(
        f"client of hospital [bold]{hospital_id}[/] on {device}: {train_data.n_patients} training, "
        f"{valid_data.n_patients} validation, {test_data.n_patients} test patients",
    )
    if (dp := _clients[hospital_id].dp) is not None:
        rich.print(
            f"dp-sgd of hospital [bold]{hospital_id}[/]: target epsilon {cfg.privacy.dp_epsilon}, delta "
            f"{dp.delta:.2e}, clip {cfg.privacy.dp_clip}, sample rate {dp.sample_rate:.2e}, noise {dp.noise:.3f}",
        )

    return _clients[hospital_id]


def _setup_dp(cfg: DotDict[str, Any], model: torch.nn.Module, data: CamelyonData) -> DotDict[str, Any]:
    # dp-sgd with per-sample gradients
    ModuleValidator.validate(model, strict=True)
    dataset = PatchDataset(data, np.concatenate([h.indices for h in data.hospitals]))

    # sample rate of the poisson batches as defined by opacus' DPDataLoader
    sample_rate = 1.0 / math.ceil(len(dataset) / cfg.training.batch_size)
    delta = cfg.privacy.dp_delta if cfg.privacy.dp_delta > 0 else 1.0 / len(dataset)
    noise = get_noise_multiplier(
        target_epsilon=cfg.privacy.dp_epsilon,
        target_delta=delta,
        sample_rate=sample_rate,
        steps=cfg.federation.n_rounds * cfg.federation.local_steps,
        accountant="rdp",
    )

    return DotDict(
        # hooks are registered on the wrapped model, so weights are still loaded into and read from the model
        model=GradSampleModule(model),
        dataset=dataset,
        sample_rate=sample_rate,
        delta=delta,
        noise=noise,
    )


def _load_global(
    c: DotDict[str, Any],
    arrays: ArrayRecord,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float]:
    # global model state, scaffold control variates and the time for decryption
    if CKKS_KEY not in arrays:
        return *_split_arrays(arrays), 0.0
    t0 = time.perf_counter()
    state = decrypt_state(c.ckks_ctx, _array_to_bytes(arrays[CKKS_KEY]), c.model.state_dict())
    return state, {}, time.perf_counter() - t0


def _validate(c: DotDict[str, Any], split: str) -> tuple[float, float]:
    # loss and accuracy of the current model on a split of the own hospital
    loss, _, (acc,) = validate(
        model=cast(ValidModel, c.model),
        sampler=build_sampler(c.data[split], shuffle=False, repeat=False),
        loss_fn=c.loss_fn,
        batch_size=c.cfg.validation.batch_size,
        device=c.device,
    )
    return loss, acc


@client_app.train()
def client_train(msg: Message, context: Context) -> Message:
    c = _setup_client(context)
    config: dict[str, Any] = dict(msg.content.config_records["config"])

    # generators for patch sampling and augmentation
    round_seed = c.cfg.general.seed * 1_000_000 + c.hospital_id * 1_000 + int(config["server-round"])
    sampler = build_sampler(
        c.data["train"],
        shuffle=True,
        repeat=True,
        generator=torch.Generator().manual_seed(round_seed),
    )
    c.model.generator = torch.Generator(device=c.device).manual_seed(round_seed)

    # reset to global model, and get the server control variate of scaffold
    global_state, server_variate, decrypt_time = _load_global(c, msg.content.array_records["arrays"])
    c.model.load_state_dict(global_state)
    params = dict(c.model.named_parameters())
    strategy = c.cfg.federation.strategy

    # fedprox: proximal term pulling the local towards the global weights
    extra_loss = None
    if strategy == "fedprox":
        global_params = {name: p.detach().clone() for name, p in params.items()}

        def extra_loss() -> torch.Tensor:
            prox = sum(((p - global_params[name]) ** 2).sum() for name, p in params.items())
            return 0.5 * c.cfg.federation.fedprox_mu * cast(torch.Tensor, prox)

    # scaffold: correct gradients by c - c_k, with the new client variate c_k^+ as the mean gradient at the global
    # weights (option I of the paper, independent of the local optimizer)
    on_backward = None
    if strategy == "scaffold":
        zeros = {name: torch.zeros_like(p) for name, p in params.items()}
        old_variate = (
            {k: v.to(c.device) for k, v in context.state.array_records["scaffold-ck"].to_torch_state_dict().items()}
            if "scaffold-ck" in context.state.array_records
            else zeros
        )
        server_variate = {k: v.to(c.device) for k, v in server_variate.items()} or zeros
        correction = {name: server_variate[name] - old_variate[name] for name in params}
        new_variate = _mean_gradients(c, round_seed)

        def on_backward() -> None:
            for name, p in params.items():
                if p.grad is not None:
                    p.grad += correction[name]

    # perform local training steps with a fresh optimizer, timed until the loss is synchronized
    dp_epsilon = float("nan")
    t0 = time.perf_counter()
    if c.dp is None:
        loss = train_steps(
            model=c.model,
            optimizer=build_optimizer(c.model, c.cfg, learning_rate=float(config["lr"])),
            loss_fn=c.loss_fn,
            sampler=sampler,
            device=c.device,
            n_steps=c.cfg.federation.local_steps,
            batch_size=c.cfg.training.batch_size,
            max_grad_norm=c.cfg.training.max_grad_norm,
            extra_loss=extra_loss,
            on_backward=on_backward,
        )
    else:
        loss, dp_epsilon = _train_steps_dp(c, context, float(config["lr"]), round_seed, extra_loss)
    train_time = time.perf_counter() - t0

    # reply with the local weights
    state = c.model.state_dict()
    encrypt_time = 0.0
    if c.ckks_ctx is None:
        arrays = ArrayRecord(state)
        update_bytes = sum(v.numel() * v.element_size() for v in state.values() if v.is_floating_point())
    else:
        t0 = time.perf_counter()
        payload = encrypt_state(c.ckks_ctx, state)
        encrypt_time = time.perf_counter() - t0
        update_bytes = len(payload)
        arrays = ArrayRecord({CKKS_KEY: _bytes_to_array(payload)})
        if c.cfg.privacy.ckks_check:
            arrays = ArrayRecord({
                **dict(arrays.items()),
                **{
                    f"{PLAIN_PREFIX}{k}": Array(v.detach().cpu().numpy())
                    for k, v in state.items()
                    if v.is_floating_point()
                },
            })

    # for scaffold, also add the variate chagne
    if strategy == "scaffold":
        context.state["scaffold-ck"] = ArrayRecord({k: v.cpu() for k, v in new_variate.items()})
        arrays = ArrayRecord({
            **dict(arrays.items()),
            **{
                f"{SCAFFOLD_PREFIX}{name}": Array((new_variate[name] - old_variate[name]).cpu().numpy())
                for name in params
            },
        })

    # local model on the own validation and test patients
    local_valid_loss, local_valid_acc = _validate(c, "valid")
    _, local_test_acc = _validate(c, "test")

    metrics = {
        "train-loss": loss,
        "local-valid-loss": local_valid_loss,
        "local-valid-acc": local_valid_acc,
        "local-test-acc": local_test_acc,
        "hospital-id": c.hospital_id,
        "num-examples": c.data["train"].n_patches,
        "dp-epsilon": dp_epsilon,
        "ckks-encrypt-time": encrypt_time,
        "ckks-decrypt-time": decrypt_time,
        "update-bytes": update_bytes,
        "train-time": train_time,
    }
    return Message(RecordDict({"arrays": arrays, "metrics": MetricRecord(metrics)}), reply_to=msg)


def _train_steps_dp(
    c: DotDict[str, Any],
    context: Context,
    lr: float,
    seed: int,
    extra_loss: Callable[[], torch.Tensor] | None = None,
) -> tuple[float, float]:
    # local training steps with dp-sgd, returns the mean loss and the epsilon spent over all rounds so far
    dp = c.dp
    params = [p for p in c.model.parameters() if p.requires_grad]

    # accountant with the steps of previous rounds, kept in the context state
    accountant = RDPAccountant()
    n_prev = int(cast(int, context.state.config_records["dp"]["steps"])) if "dp" in context.state.config_records else 0
    if n_prev > 0:
        accountant.history = [(dp.noise, dp.sample_rate, n_prev)]

    # clipping of per-sample gradients and noise, normalized by the expected batch size
    optimizer = DPOptimizer(
        build_optimizer(c.model, c.cfg, learning_rate=lr),
        noise_multiplier=dp.noise,
        max_grad_norm=c.cfg.privacy.dp_clip,
        expected_batch_size=round(dp.sample_rate * len(dp.dataset)),
        generator=torch.Generator(device=c.device).manual_seed(seed),
    )
    optimizer.attach_step_hook(accountant.get_optimizer_hook_fn(sample_rate=dp.sample_rate))

    # batches with poisson sampling, repeated over epochs
    loader = DPDataLoader.from_data_loader(
        torch.utils.data.DataLoader(dp.dataset, batch_size=c.cfg.training.batch_size),
        generator=torch.Generator().manual_seed(seed),
    )

    def batches() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            yield from loader

    dp.model.train()
    loss_sum = torch.zeros((), device=c.device)
    n_steps = c.cfg.federation.local_steps
    for _, (images, labels) in zip(range(n_steps), batches()):  # ensure only n_steps
        optimizer.zero_grad(set_to_none=True)
        loss = c.loss_fn(dp.model(images.to(c.device)), labels.to(c.device)).mean()
        loss_sum += loss.detach()
        loss.backward()
        if extra_loss is None:
            optimizer.step()
        elif optimizer.pre_step():
            # terms like the proximal term of fedprox do not depend on data and thus have no per-sample gradients,
            # add their gradients after clipping and noise
            for p, g in zip(params, torch.autograd.grad(extra_loss(), params)):
                cast(torch.Tensor, p.grad).add_(g)
            optimizer.original_optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    context.state["dp"] = ConfigRecord({"steps": sum(n for _, _, n in accountant.history)})
    return loss_sum.item() / n_steps, accountant.get_epsilon(delta=dp.delta)


def _mean_gradients(c: DotDict[str, Any], seed: int) -> dict[str, torch.Tensor]:
    # mean gradients of the training loss over a few batches at the current weights
    sampler = build_sampler(
        c.data["train"],
        shuffle=True,
        repeat=True,
        generator=torch.Generator().manual_seed(seed + 500),
    )
    n_batches = c.cfg.federation.scaffold_batches
    params = dict(c.model.named_parameters())
    grads = {name: torch.zeros_like(p) for name, p in params.items()}
    c.model.train()
    for _, (images, labels) in zip(range(n_batches), sampler.iter(c.cfg.training.batch_size)):
        c.model.zero_grad(set_to_none=True)
        c.loss_fn(c.model(images.to(c.device)), labels.to(c.device)).mean().backward()
        for name, p in params.items():
            if p.grad is not None:
                grads[name] += p.grad / n_batches
    c.model.zero_grad(set_to_none=True)
    return grads


@client_app.evaluate()
def client_evaluate(msg: Message, context: Context) -> Message:
    c = _setup_client(context)
    split = str(dict(msg.content.config_records["config"]).get("split", "valid"))

    # reset to global model
    c.model.load_state_dict(_load_global(c, msg.content.array_records["arrays"])[0])

    loss, acc = _validate(c, split)

    # collect metrics
    metrics: dict[str, Any] = {
        f"{split}-loss": loss,
        f"{split}-acc": acc,
        "hospital-id": c.hospital_id,
        "num-examples": c.data[split].n_patches,
    }
    if split == "test":
        metrics.update({
            "num-train": c.data["train"].n_patches,
            "train-patients": get_patient_ids(c.data["train"])[c.hospital_id],
            "valid-patients": get_patient_ids(c.data["valid"])[c.hospital_id],
            "test-patients": get_patient_ids(c.data["test"])[c.hospital_id],
        })

    content = RecordDict({"metrics": MetricRecord(metrics)})
    # with ckks, the final model is only released to the server with the test results
    if split == "test" and c.ckks_ctx is not None:
        content["arrays"] = ArrayRecord(c.model.state_dict())
    return Message(content, reply_to=msg)


#
# server
#

server_app = ServerApp()


class _Strategy(FedAdam):
    """
    FedAvg, FedProx (client side only), FedAdam or SCAFFOLD, with per-client metrics and update statistics.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, cfg: DotDict[str, Any], **kwargs: Any) -> None:
        fed = cfg.federation
        super().__init__(
            eta=fed.fedadam_lr,
            eta_l=cfg.optimizer.learning_rate,
            beta_1=fed.fedadam_beta1,
            beta_2=fed.fedadam_beta2,
            tau=fed.fedadam_tau,
            **kwargs,
        )
        self.optimizer = optimizer
        self.cfg = cfg
        # metrics of the last train and evaluate replies per hospital id
        self.client_metrics: dict[str, dict[int, dict[str, Any]]] = {"train": {}, "evaluate": {}}
        # global weights sent in the current round
        self.global_arrays: ArrayRecord | None = None
        # norm of the mean client update of the last round
        self.update_norm = float("nan")
        # server control variate of scaffold
        self.scaffold_variate: dict[str, np.ndarray] = {}
        # time of the last aggregation, and of the last training round from sending the global model until the
        # aggregate is ready (local training, encryption, transfer and aggregation)
        self.aggregate_time = float("nan")
        self.round_time = float("nan")
        self._round_start = float("nan")
        # the server only holds the public ckks context, the secret one is loaded only for checks
        self.ckks_ctx = load_ckks_context(_ckks_dir(), secret=False) if cfg.privacy.ckks else None
        self.ckks_check_ctx = load_ckks_context(_ckks_dir(), secret=True) if cfg.privacy.ckks_check else None
        # max absolute difference between the decrypted and the plain mean of the last round
        self.ckks_error = float("nan")

    def _store_client_metrics(self, key: str, replies: list[Message]) -> None:
        self.client_metrics[key] = {}
        for msg in replies:
            if msg.has_content():
                metrics: dict[str, Any] = dict(msg.content.metric_records["metrics"])
                self.client_metrics[key][int(metrics["hospital-id"])] = metrics

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        # send current learning rate to clients
        self._round_start = time.perf_counter()
        config["lr"] = float(self.optimizer.param_groups[0]["lr"])
        self.global_arrays = arrays
        # scaffold: send the server control variate along with the weights
        if self.scaffold_variate:
            arrays = ArrayRecord({
                **dict(arrays.items()),
                **{f"{SCAFFOLD_PREFIX}{k}": Array(v) for k, v in self.scaffold_variate.items()},
            })
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        replies = list(replies)
        self._store_client_metrics("train", replies)
        strategy = self.cfg.federation.strategy
        t0 = time.perf_counter()
        if self.ckks_ctx is not None:
            return self._aggregate_train_ckks(replies, t0)
        if strategy == "fedadam":
            arrays, metrics = super().aggregate_train(server_round, replies)
        else:
            arrays, metrics = FedAvg.aggregate_train(self, server_round, replies)
        if arrays is None or self.global_arrays is None:
            self._stop_timers(t0)
            return arrays, metrics

        if strategy == "scaffold":
            # weighted mean of the client variate changes, which is the full mean as all clients take part
            mean_state, mean_variate_change = _split_arrays(arrays)
            for k, v in mean_variate_change.items():
                self.scaffold_variate[k] = self.scaffold_variate.get(k, 0.0) + v.numpy()
            # global step with the server learning rate on the mean client update
            old_state = self.global_arrays.to_torch_state_dict()
            lr = self.cfg.federation.scaffold_lr
            arrays = ArrayRecord({k: old_state[k] + lr * (v - old_state[k]) for k, v in mean_state.items()})
        self._stop_timers(t0)

        self._store_update_stats(replies)
        return arrays, metrics

    def _stop_timers(self, t0: float) -> None:
        now = time.perf_counter()
        self.aggregate_time = now - t0
        self.round_time = now - self._round_start

    def _aggregate_train_ckks(
        self,
        replies: list[Message],
        t0: float,
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        # weighted mean of the encrypted client weights, without decryption
        valid, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid:
            self._stop_timers(t0)
            return None, None
        contents = [msg.content for msg in valid]
        weights = [float(cast(float, rd.metric_records["metrics"][self.weighted_by_key])) for rd in contents]
        payloads = [_array_to_bytes(rd.array_records["arrays"][CKKS_KEY]) for rd in contents]
        mean = aggregate_encrypted(self.ckks_ctx, payloads, weights)
        metrics = self.train_metrics_aggr_fn(contents, self.weighted_by_key)
        self._stop_timers(t0)

        # diagnostics, not timed: compare the decrypted with the plain mean
        if self.ckks_check_ctx is not None:
            decrypted = np.asarray(ts.ckks_vector_from(self.ckks_check_ctx, mean).decrypt())
            plain = sum(
                w * np.concatenate([
                    v.numpy().astype(np.float64).ravel()
                    for k, v in rd.array_records["arrays"].items()
                    if k.startswith(PLAIN_PREFIX)
                ])
                for w, rd in zip(weights, contents)
            ) / sum(weights)
            self.ckks_error = float(np.abs(decrypted - plain).max())

        return ArrayRecord({CKKS_KEY: _bytes_to_array(mean)}), metrics

    def _store_update_stats(self, replies: list[Message]) -> None:
        # client updates "w_k - w" and their weighted mean delta as flat vectors over the float weights, the
        # same measure for all strategies, independent of the server optimizer
        def flatten(arrays: ArrayRecord) -> torch.Tensor:
            state = _split_arrays(arrays)[0]
            return torch.cat([t.flatten().double() for t in state.values() if t.is_floating_point()])

        assert self.global_arrays is not None
        w_old = flatten(self.global_arrays)
        valid = [msg for msg in replies if msg.has_content()]
        hospitals = [int(cast(int, msg.content.metric_records["metrics"]["hospital-id"])) for msg in valid]
        weights = [float(cast(float, msg.content.metric_records["metrics"]["num-examples"])) for msg in valid]
        client_updates = [flatten(msg.content.array_records["arrays"]) - w_old for msg in valid]
        update = sum(w * u for w, u in zip(weights, client_updates)) / sum(weights)
        update = cast(torch.Tensor, update)
        self.update_norm = float(update.norm())
        for h, client_update in zip(hospitals, client_updates):
            self.client_metrics["train"][h].update({
                "update-norm": float(client_update.norm()),
                # distance to the mean update, i.e. the drift of the client
                "drift": float((client_update - update).norm()),
                "update-cos": float(torch.nn.functional.cosine_similarity(client_update, update, dim=0)),
            })

    def aggregate_evaluate(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> MetricRecord | None:
        replies = list(replies)
        self._store_client_metrics("evaluate", replies)
        return super().aggregate_evaluate(server_round, replies)


@server_app.main()
def server_main(grid: Grid, context: Context) -> None:
    cfg = config_from_run_config(context.run_config)
    _check_privacy(cfg)
    n_clients = len(cfg.data.hospitals)

    run_name = get_run_name(cfg)
    rich.print(f"run name: [bold]{run_name}[/]")
    model_path = os.path.join(os.environ["FLB_OUTPUT_DIR"], "models", MODEL_TYPE, f"{run_name}.pt")

    # initial global model
    model, model_kwargs = build_model(cfg, generator=torch.Generator().manual_seed(cfg.general.seed))
    rich.print(f"model parameters: [bold]{sum(p.numel() for p in model.parameters()):_}[/]")

    # ckks keys, created here only as a stand-in for a key setup among the hospitals, the server itself only loads
    # the public context
    if cfg.privacy.ckks and not os.path.exists(os.path.join(_ckks_dir(), "secret.ctx")):
        create_ckks_keys(_ckks_dir())
        rich.print(f"created ckks keys in {_ckks_dir()}")

    # lr schedule on the server, driven by the aggregated validation loss per round via a placeholder optimizer
    lr_optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=cfg.optimizer.learning_rate)
    scheduler = PlateauLRScheduler(
        lr_optimizer,
        patience=cfg.scheduler.patience,
        factor=cfg.scheduler.factor,
        min_scale=cfg.scheduler.min_scale,
    )

    # best state and early stopping as in training.train, in units of rounds
    best: DotDict[str, Any] = DotDict(loss=float("inf"), round=-1, arrays=None)
    stop_state: DotDict[str, Any] = DotDict(ref_loss=float("inf"), ref_round=-1, min_scale_round=-1)

    # metrics per round
    history: list[Round] = []

    def should_stop(server_round: int, result: Result) -> bool:
        valid: dict[str, Any] = dict(result.evaluate_metrics_clientapp[server_round])
        loss = float(valid["valid-loss"])
        train: dict[str, Any] = dict(result.train_metrics_clientapp[server_round])
        train_loss = float(train["train-loss"])
        lr = float(lr_optimizer.param_groups[0]["lr"])

        train_metrics = strategy.client_metrics["train"]
        valid_metrics = strategy.client_metrics["evaluate"]
        hospitals = {
            h: HospitalRound(
                valid_loss=float(m["valid-loss"]),
                valid_acc=float(m["valid-acc"]),
                valid_n=int(m["num-examples"]),
                train_loss=float(train_metrics[h]["train-loss"]),
                local_valid_loss=float(train_metrics[h]["local-valid-loss"]),
                local_valid_acc=float(train_metrics[h]["local-valid-acc"]),
                local_test_acc=float(train_metrics[h]["local-test-acc"]),
                update_norm=float(train_metrics[h].get("update-norm", float("nan"))),
                drift=float(train_metrics[h].get("drift", float("nan"))),
                update_cos=float(train_metrics[h].get("update-cos", float("nan"))),
                dp_epsilon=float(train_metrics[h]["dp-epsilon"]),
                ckks_encrypt_time=float(train_metrics[h]["ckks-encrypt-time"]),
                ckks_decrypt_time=float(train_metrics[h]["ckks-decrypt-time"]),
                update_bytes=int(train_metrics[h]["update-bytes"]),
                train_time=float(train_metrics[h]["train-time"]),
            )
            for h, m in sorted(valid_metrics.items())
        }
        mean_acc = sum(m.valid_acc for m in hospitals.values()) / len(hospitals)
        history.append(
            Round(
                round=server_round,
                lr=lr,
                train_loss=train_loss,
                valid_loss=loss,
                valid_acc=float(valid["valid-acc"]),
                update_norm=strategy.update_norm,
                aggregate_time=strategy.aggregate_time,
                round_time=strategy.round_time,
                ckks_error=strategy.ckks_error,
                hospitals=hospitals,
            ),
        )

        if is_best := loss < best.loss:
            best.update(loss=loss, round=server_round, arrays=result.arrays)

        scheduler.observe(loss)
        # the placeholder optimizer has nothing to update, its step only keeps the scheduler from warning
        lr_optimizer.step()
        scheduler.step()
        if stop_state.min_scale_round < 0 and scheduler.ended:
            stop_state.min_scale_round = server_round

        stop = False
        if loss < stop_state.ref_loss - cfg.validation.min_delta:
            stop_state.ref_loss = loss
            stop_state.ref_round = server_round
        elif stop_state.min_scale_round >= 0:
            stop = server_round - max(stop_state.ref_round, stop_state.min_scale_round) >= (
                cfg.validation.stopping_patience
            )

        hospital_accs = " ".join(f"{m.valid_acc:.2f}" for m in hospitals.values())
        console.print(
            f"[dim]round[/] [bold]{server_round:>4}[/]  train [bold cyan]{train_loss:.4f}[/]  "
            f"valid [bold {'green' if is_best else 'cyan'}]{loss:.4f}[/]  [dim]acc[/] "
            f"[magenta]{float(valid['valid-acc']):.3f}[/]  [dim]mean[/] [magenta]{mean_acc:.3f}[/]  "
            f"[dim]per hospital[/] {hospital_accs}  [dim]lr[/] {lr:.1e}"
            + (f"  [dim]max eps[/] {max(m.dp_epsilon for m in hospitals.values()):.2f}" if dp else "")
            + ("  [bold green]best[/]" if is_best else ""),
        )
        if stop:
            rich.print(f"no significant improvement since round [bold]{stop_state.ref_round}[/], stop training")
        return stop

    rich.print(f"strategy: [bold]{cfg.federation.strategy}[/]")
    dp = cfg.privacy.dp_epsilon > 0
    if dp:
        rich.print(f"dp-sgd: target epsilon [bold]{cfg.privacy.dp_epsilon}[/] per hospital, clip {cfg.privacy.dp_clip}")
    if cfg.privacy.ckks:
        rich.print(f"ckks: [bold]on[/]{' with checks' if cfg.privacy.ckks_check else ''}")
    strategy = _Strategy(
        lr_optimizer,
        cfg,
        fraction_train=1.0,
        fraction_evaluate=1.0,
        min_train_nodes=n_clients,
        min_evaluate_nodes=n_clients,
        min_available_nodes=n_clients,
    )
    strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(model.state_dict()),
        num_rounds=cfg.federation.n_rounds,
        train_config=ConfigRecord({"lr": float(cfg.optimizer.learning_rate)}),
        evaluate_config=ConfigRecord({"split": "valid"}),
        should_stop=should_stop,
    )
    if best.arrays is None:
        msg = "no best model found, no round finished"
        raise RuntimeError(msg)
    rich.print(f"best global model from round {best.round}")

    # evaluate the best model
    messages = strategy.configure_evaluate(best.round, best.arrays, ConfigRecord({"split": "test"}), grid)
    reply_contents = [m.content for m in grid.send_and_receive(messages) if m.has_content()]
    replies: list[dict[str, Any]] = [dict(rd.metric_records["metrics"]) for rd in reply_contents]
    if len(replies) != n_clients:
        raise RuntimeError(f"got test results from {len(replies)} of {n_clients} clients")
    replies.sort(key=lambda m: int(m["hospital-id"]))
    hospital_ids = [int(m["hospital-id"]) for m in replies]

    # per hospital, pooled, and averaged with the training sizes of the hospitals (as in fedavg)
    test_accs = summarize_test_accs(
        hospital_ids,
        [float(m["test-acc"]) for m in replies],
        [int(m["num-examples"]) for m in replies],
        [int(m["num-train"]) for m in replies],
    )
    print("accuracies on held-out patients:")
    for name, acc in test_accs.items():
        rich.print(f"  {name:<10}: [bold]{acc:.4f}[/]")

    # checkpoint in the same format as in local training
    cfg.data.hospitals = hospital_ids
    checkpoint = create_checkpoint(
        cfg=cfg,
        model_kwargs=model_kwargs,
        model_state=(
            reply_contents[0].array_records["arrays"].to_torch_state_dict()
            if cfg.privacy.ckks
            else best.arrays.to_torch_state_dict()
        ),
        step=best.round,
        valid_loss=best.loss,
        test_accs=test_accs,
        splits={
            split: {h: [int(i) for i in m[f"{split}-patients"]] for h, m in zip(hospital_ids, replies)}
            for split in ("train", "valid", "test")
        },
        history=[entry.to_dict() for entry in history],
    )
    save_checkpoint(model_path, checkpoint)
    print(f"saved model at {model_path}")
