"""
Tools for loading and handling Camelyon17 data, as well as meta data about hospitals and patients.

TODOs:
- maybe switch to Pydantic
"""

from __future__ import annotations

__all__ = [
    "CamelyonData",
    "ConcatArray",
    "Hospital",
    "Patient",
    "convert_camelyon",
    "get_camelyon_dir",
    "get_hospital_paths",
    "get_patient_ids",
    "hospital_name",
    "load_camelyon",
]

import dataclasses
import functools
import io
import math
import os
import tarfile

import numpy as np
import torch

from flbench._types import Sequence

# static info
image_size = 96
n_hospitals = 5
_archive_name = "camelyon17_v1.0.tar.gz"

# labels 0 and 1
class_names = ["normal", "tumor"]

# image channels 0, 1 and 2
channel_names = ["red", "green", "blue"]


def hospital_name(hospital_id: int) -> str:
    return f"Hospital {hospital_id}"


@dataclasses.dataclass
class Patient:
    """
    Parent data container.
    """

    # unique id
    id: int
    # reference to hospital
    hospital_id: int
    # number of tumor patches
    n_tumor: int
    # patch indices in image array
    indices: np.ndarray = dataclasses.field(repr=False)
    # slide ids
    slides: set[int]

    @property
    def n_slides(self) -> int:
        return len(self.slides)

    @property
    def n_patches(self) -> int:
        return len(self.indices)

    @property
    def tumor_fraction(self) -> float:
        return self.n_tumor / self.n_patches


@dataclasses.dataclass
class Hospital:
    """
    A hospital and its patients.
    """

    # unique hd
    id: int
    # patients
    patients: list[Patient] = dataclasses.field(repr=False)

    @property
    def name(self) -> str:
        return hospital_name(self.id)

    @property
    def n_patients(self) -> int:
        return len(self.patients)

    @property
    def n_slides(self) -> int:
        return sum(p.n_slides for p in self.patients)

    @property
    def n_patches(self) -> int:
        return sum(p.n_patches for p in self.patients)

    @property
    def n_tumor(self) -> int:
        return sum(p.n_tumor for p in self.patients)

    @property
    def tumor_fraction(self) -> float:
        return self.n_tumor / self.n_patches

    @functools.cached_property
    def indices(self) -> np.ndarray:
        # array of sorted patch indices of all patients
        return np.sort(np.concatenate([p.indices for p in self.patients]))


class ConcatArray:
    """
    Read-only concatenated view of arrays along the first axis with the purpose to treat data of multiple hospitals as a
    single array (for centralized training). This class implements the bare minimum interface to read data through
    (advanced) indexing across input arrays.
    """

    def __init__(self, arrays: Sequence[np.ndarray]) -> None:
        super().__init__()

        self.arrays = list(arrays)

        # fixed offsets, shape and dtype
        self.offsets = np.cumsum([0, *(len(a) for a in self.arrays)])
        self.shape = (int(self.offsets[-1]), *self.arrays[0].shape[1:])
        self.dtype = self.arrays[0].dtype

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.arrays)

    def __getitem__(self, index: int | slice | np.ndarray) -> np.ndarray:
        # TODO: is there a numpy internal function to simplify this indexing logic?
        # single values
        if isinstance(index, (int, np.integer)):
            # wrap-around
            index = int(index) + (len(self) if index < 0 else 0)
            i = int(np.searchsorted(self.offsets, index, side="right")) - 1
            return self.arrays[i][index - self.offsets[i]]

        # convert index to pure integer array
        if isinstance(index, slice):
            index = np.arange(len(self))[index]
        index = np.asarray(index)
        if index.dtype == bool:
            index = np.flatnonzero(index)

        # gather into once-allocated output array
        out = np.empty((len(index), *self.shape[1:]), dtype=self.dtype)
        source = np.searchsorted(self.offsets, index, side="right") - 1  # TODO: "right" correct, but maybe too slow?
        for i in np.unique(source):
            mask = source == i
            out[mask] = self.arrays[i][index[mask] - self.offsets[i]]

        return out


@dataclasses.dataclass
class CamelyonData:
    """
    All patches with labels and slide ids, plus the hospital -> patient structure.
    """

    # hospitals
    hospitals: list[Hospital]
    images: np.ndarray | ConcatArray = dataclasses.field(repr=False)
    labels: np.ndarray = dataclasses.field(repr=False)
    slides: np.ndarray = dataclasses.field(repr=False)

    def __post_init__(self) -> None:
        # ensure all arrays have the same length
        if not len(self.images) == len(self.labels) == len(self.slides):
            raise ValueError(
                f"got {len(self.images)} images, {len(self.labels)} labels and {len(self.slides)} slide ids",
            )

    @property
    def patients(self) -> list[Patient]:
        return [p for h in self.hospitals for p in h.patients]

    @property
    def n_hospitals(self) -> int:
        return len(self.hospitals)

    @property
    def n_patients(self) -> int:
        return sum(h.n_patients for h in self.hospitals)

    @property
    def n_slides(self) -> int:
        return sum(h.n_slides for h in self.hospitals)

    @property
    def n_patches(self) -> int:
        return sum(h.n_patches for h in self.hospitals)

    @property
    def n_tumor(self) -> int:
        return sum(h.n_tumor for h in self.hospitals)

    @property
    def tumor_fraction(self) -> float:
        return self.n_tumor / self.n_patches

    def split(self, train_fraction: float, generator: torch.Generator) -> tuple[CamelyonData, CamelyonData]:
        """
        Randomly splits the patients of each hospital into a training and a test set.
        """
        if not 0 < train_fraction < 1:
            raise ValueError(f"train_fraction must be between 0 and 1, got {train_fraction}")

        # create one seed per hospital (by id), randomly and simultaneously from the generator
        seeds = torch.randint(2**62, (n_hospitals,), generator=generator, device=generator.device).tolist()

        train_hospitals = []
        test_hospitals = []
        for h in self.hospitals:
            if h.n_patients < 2:
                raise ValueError(f"cannot split {h.n_patients} patient(s) of {h.name}")
            # determine number of patentients for training, rounding towards an even split
            n_train = round(train_fraction * h.n_patients, 9)
            n_train = math.floor(n_train) if train_fraction > 0.5 else math.ceil(n_train)
            n_train = min(max(n_train, 1), h.n_patients - 1)
            # actual splitting
            hospital_generator = torch.Generator(device=generator.device).manual_seed(seeds[h.id])
            order = torch.randperm(h.n_patients, generator=hospital_generator, device=generator.device).tolist()
            train_hospitals.append(Hospital(id=h.id, patients=[h.patients[i] for i in sorted(order[:n_train])]))
            test_hospitals.append(Hospital(id=h.id, patients=[h.patients[i] for i in sorted(order[n_train:])]))

        # return copies with just hospital references replaced to keep data in memory once
        return (
            dataclasses.replace(self, hospitals=train_hospitals),
            dataclasses.replace(self, hospitals=test_hospitals),
        )


def get_camelyon_dir() -> str:
    """
    Returns the directory where the Camelyon17 dataset is stored.
    """
    if "FLB_CAMELYON_DIR" in os.environ:
        return os.environ["FLB_CAMELYON_DIR"]
    if "FLB_DATA_DIR" not in os.environ:
        raise ValueError("FLB_DATA_DIR must be set if FLB_CAMELYON_DIR is not specified")
    return os.path.join(os.environ["FLB_DATA_DIR"], "camelyon17")


def get_hospital_paths(hospital_id: int, camelyon_dir: str | None = None) -> tuple[str, str]:
    """
    Returns the paths of the image and meta data files of a hospital.
    """
    if camelyon_dir is None:
        camelyon_dir = get_camelyon_dir()
    hospital_dir = os.path.join(camelyon_dir, f"hospital_{hospital_id}")
    return os.path.join(hospital_dir, "images.npy"), os.path.join(hospital_dir, "meta.npz")


def get_patient_ids(data: CamelyonData) -> dict[int, list[int]]:
    """
    Ids of the patients of *data* per hospital id.
    """
    return {h.id: [p.id for p in h.patients] for h in data.hospitals}


def load_camelyon(
    hospital_ids: Sequence[int] | None = None,
    camelyon_dir: str | None = None,
    *,
    archive: str | None = None,
    mmap: bool = True,
) -> CamelyonData:
    """
    Loads Camelyon17 data of *hospital_ids*, defaulting to all hospitals.
    """
    if camelyon_dir is None:
        camelyon_dir = get_camelyon_dir()
    if hospital_ids is None:
        hospital_ids = list(range(n_hospitals))
    paths = {h: get_hospital_paths(h, camelyon_dir) for h in hospital_ids}

    # convert once if necessary
    if not all(os.path.exists(path) for hospital_paths in paths.values() for path in hospital_paths):
        convert_camelyon(archive, camelyon_dir)

    # load
    hospitals = []
    images = []
    labels = []
    slides = []
    offset = 0
    for h in hospital_ids:
        images_path, meta_path = paths[h]
        images.append(np.load(images_path, mmap_mode="r"))
        with np.load(meta_path) as f:
            tumor, slide, patient = (f[key] for key in ("tumor", "slide", "patient"))

        # group rows by patient, ascending within a patient
        order = np.argsort(patient, kind="stable")
        patient_ids, starts = np.unique(patient[order], return_index=True)
        patients = [
            Patient(
                id=int(patient_id),
                hospital_id=h,
                n_tumor=int(tumor[indices].sum()),
                indices=indices + offset,  # global index across hospitals
                slides=set(slide[indices].tolist()),
            )
            for patient_id, indices in zip(patient_ids, np.split(order, starts[1:]))
        ]

        hospitals.append(Hospital(id=h, patients=patients))
        labels.append(tumor)
        slides.append(slide)
        offset += len(tumor)

    return CamelyonData(
        hospitals=hospitals,
        # memory-mapped arrays are kept separate, otherwise they would be read into memory
        images=(images[0] if len(images) == 1 else ConcatArray(images)) if mmap else np.concatenate(images),
        labels=np.concatenate(labels),
        slides=np.concatenate(slides),
    )


def convert_camelyon(
    archive: str | None = None,
    camelyon_dir: str | None = None,
    *,
    overwrite: bool = False) -> None:
    """
    Converts the camelyon *archive* into `images.npy` and `meta.npz` per hospital in *camelyon_dir*.
    """
    import pandas as pd
    from PIL import Image

    if camelyon_dir is None:
        camelyon_dir = get_camelyon_dir()
    paths = {h: get_hospital_paths(h, camelyon_dir) for h in range(n_hospitals)}
    if not overwrite and all(os.path.exists(path) for hospital_paths in paths.values() for path in hospital_paths):
        print(f"converted files already exist in {camelyon_dir}, skipping conversion")
        return

    if archive is None:
        archive = os.path.join(camelyon_dir, _archive_name)

    # first read metadata.csv from the archive
    meta = None
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if os.path.basename(member.name) == "metadata.csv":
                f = tar.extractfile(member)
                assert f is not None
                # read patient ids as strings to maintain leading zeros
                meta = pd.read_csv(io.BytesIO(f.read()), index_col=0, dtype={"patient": "str"})
                break
    if meta is None:
        raise ValueError(f"no metadata.csv found in {archive}")
    centers = meta["center"].to_numpy(np.int64)
    if set(np.unique(centers).tolist()) != set(range(n_hospitals)):
        raise ValueError(f"expected hospitals 0 to {n_hospitals - 1}, got {np.unique(centers).tolist()}")
    # map file name to row index in the meta data
    rows = {
        f"patch_patient_{patient}_node_{node}_x_{x}_y_{y}.png": i
        for i, (patient, node, x, y) in enumerate(zip(meta["patient"], meta["node"], meta["x_coord"], meta["y_coord"]))
    }
    print(f"found metadata of {len(rows):_} patches in {archive}")

    # row index within the hospital, keeping the order of the meta data
    masks = {h: centers == h for h in range(n_hospitals)}
    local_rows = np.empty(len(centers), dtype=np.int64)
    for mask in masks.values():
        local_rows[mask] = np.arange(mask.sum())

    # read images with row information, store them in one memory-mapped array per hospital
    images = {}
    for h, (images_path, _) in paths.items():
        os.makedirs(os.path.dirname(images_path), exist_ok=True)
        images[h] = np.lib.format.open_memmap(
            images_path,
            mode="w+",
            dtype=np.uint8,  # color channel values (0-255)
            shape=(int(masks[h].sum()), image_size, image_size, 3),  # RGB
        )
    seen = set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if (row := rows.get(os.path.basename(member.name))) is None:
                continue
            f = tar.extractfile(member)
            assert f is not None
            # read the image
            images[centers[row]][local_rows[row]] = np.asarray(Image.open(io.BytesIO(f.read())).convert("RGB"))
            seen.add(row)
            if len(seen) % 50_000 == 0:
                print(f"converted {len(seen):,} image patches to ({image_size}, {image_size}, 3) arrays")

    # flush and close the mmaps
    for array in images.values():
        array.flush()
    del images, array

    # check missing patches
    if (n_missing := len(rows) - len(seen)):
        for images_path, _ in paths.values():
            if os.path.exists(images_path):
                os.remove(images_path)
        raise ValueError(f"{n_missing} patches missing")

    # save meta data, last, as it marks a complete conversion
    for h, (_, meta_path) in paths.items():
        np.savez(
            meta_path,
            tumor=meta["tumor"].to_numpy(np.int64)[masks[h]],
            slide=meta["slide"].to_numpy(np.int64)[masks[h]],
            patient=meta["patient"].astype(int).to_numpy(np.int64)[masks[h]],
        )
