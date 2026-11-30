"""
Dataset loaders.

A loader only has to answer two questions: which subjects are there (and in
which group), and what are a subject's epoched time series. Everything else
(filtering, targets, fits) is shared.

To add your own data either
  * store it in the layout read by ``BidsEpochsLoader`` (no code needed), or
  * subclass ``DatasetLoader`` and register it with ``@register("name")``.
See docs/adding_your_data.md.
"""
import re
import zlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

LOADERS = {}


def register(name):
    """Class decorator: make a loader available as ``"loader": name``."""
    def wrap(cls):
        LOADERS[name] = cls
        return cls
    return wrap


def get_loader(dataset_cfg):
    name = dataset_cfg.get("loader", "bids_epochs")
    if name not in LOADERS:
        raise KeyError(f"Unknown loader '{name}'. Registered: {list(LOADERS)}")
    return LOADERS[name](dataset_cfg)


class DatasetLoader:
    """Base class. Subclasses implement ``subjects``, ``load_epochs`` and set
    ``self.sfreq`` (Hz; for fMRI 1 / TR)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.sfreq = cfg.get("sfreq")
        self.n_epochs = cfg.get("n_epochs")
        self.epochs_seed = cfg.get("epochs_seed", 0)
        self.max_times = cfg.get("max_times")

    def subjects(self):
        """dict {subject_id: group label}."""
        raise NotImplementedError

    def load_epochs(self, subject):
        """Array (n_epochs, n_nodes, n_times), or None if missing."""
        raise NotImplementedError

    def get_epochs(self, subject):
        """``load_epochs`` with the optional length and number of epochs.

        With ``max_times: T`` every epoch is cut to its first T samples
        (before any filtering), e.g. to compare conditions recorded for
        different lengths: the noise in FS, and so in its antisymmetric part,
        grows as the recording gets shorter.

        With ``n_epochs: N`` in the dataset config every subject contributes N
        epochs drawn at random (seeded by ``epochs_seed`` and the subject id,
        so always the same ones); subjects with fewer epochs are skipped.
        The size of the noise in FS (and so of its antisymmetric part) falls
        with the number of epochs, so a fixed N keeps subjects comparable.
        """
        epochs = self.load_epochs(subject)
        if epochs is not None and self.max_times is not None:
            if epochs.shape[-1] < self.max_times:
                print(f"{subject}: {epochs.shape[-1]} samples < max_times = "
                      f"{self.max_times}, skipped")
                return None
            epochs = epochs[..., :self.max_times]
        if epochs is None or self.n_epochs is None:
            return epochs
        if len(epochs) < self.n_epochs:
            print(f"{subject}: {len(epochs)} epochs < n_epochs = "
                  f"{self.n_epochs}, skipped")
            return None
        rng = np.random.default_rng(
            [self.epochs_seed, zlib.crc32(subject.encode())])
        idx = np.sort(rng.choice(len(epochs), self.n_epochs, replace=False))
        return epochs[idx]


def read_participants(root, cfg):
    """<root>/participants.tsv with ``participants_filter`` ({column: [allowed
    values]}) applied."""
    df = pd.read_csv(Path(root) / "participants.tsv", sep="\t")
    for column, allowed in cfg.get("participants_filter", {}).items():
        df = df[df[column].isin(allowed)]
    return df


def participant_groups(df, cfg):
    """{participant_id: group}, the group from ``group_column`` (default
    "classification")."""
    col = cfg.get("group_column", "classification")
    return dict(zip(df["participant_id"].astype(str), df[col].astype(str)))


@register("bids_epochs")
class BidsEpochsLoader(DatasetLoader):
    """Epoched data in the fdt_eeg layout (UCM MEG, UniRoma EEG, ADNI fMRI)::

        <root>/participants.tsv          participant_id, <group_column>, ...
        <root>/derivatives/<epochs_dir>/<prefix><id>/<modality>/ses-<session>/
            <prefix><id>_ses-<session>_eegEpochs.h5   dataset "eegData",
                                                      (n_epochs, n_nodes, n_times)
            <prefix><id>_ses-<session>_mtgInfo.csv    columns Label, fsample

    Config keys: root, epochs_dir, modality, session, subject_prefix (default
    ""), group_column (default "classification"), participants_filter
    ({column: [allowed values]}), sfreq (default: read from mtgInfo).
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.root = Path(cfg["root"])
        self.epochs_path = self.root / "derivatives" / cfg["epochs_dir"]
        self.prefix = cfg.get("subject_prefix", "")
        self.participants = read_participants(self.root, cfg)
        if self.sfreq is None:
            self.sfreq = self._read_sfreq()

    def subjects(self):
        return participant_groups(self.participants, self.cfg)

    def _file(self, subject, suffix):
        sub = f"{self.prefix}{subject}"
        ses = self.cfg["session"]
        return (self.epochs_path / sub / self.cfg["modality"] / f"ses-{ses}"
                / f"{sub}_ses-{ses}_{suffix}")

    def _read_sfreq(self):
        for subject in self.subjects():
            path = self._file(subject, "mtgInfo.csv")
            if path.exists():
                return float(pd.read_csv(path)["fsample"].iloc[0])
        raise FileNotFoundError(
            f"No mtgInfo.csv found under {self.epochs_path}; set 'sfreq' in "
            f"the dataset config.")

    def load_epochs(self, subject):
        path = self._file(subject, "eegEpochs.h5")
        if not path.exists():
            print(f"{subject}: no data at {path}, skipped")
            return None
        with h5py.File(path, "r") as f:
            return np.asarray(f["eegData"], dtype=float)


@register("bids_func_npy")
class BidsFuncNpyLoader(DatasetLoader):
    """One parcellated run per subject and session in a BIDS tree (e.g. the
    ADNI parcellated datasets)::

        <root>/participants.tsv          participant_id (sub-...), <group_column>
        <root>/<participant_id>/ses-<label>/func/
            <participant_id>_ses-<label>_<func_suffix>   .npy, (n_times, n_nodes)

    The run is one epoch, (1, n_nodes, n_times).

    Config keys: root, func_suffix (e.g. "task-rest_bold_Schaefer100_fmri_
    prepro_denoised_bp_008_08.npy"), session (a label, e.g. "M000", or
    "baseline": per subject the earliest ses-M<months> that has the file),
    sfreq (required: 1 / TR, there is no sidecar), group_column,
    participants_filter.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        if self.sfreq is None:
            raise ValueError("bids_func_npy needs 'sfreq' (1 / TR) in the "
                             "dataset config")
        self.root = Path(cfg["root"])
        self.participants = read_participants(self.root, cfg)

    def subjects(self):
        return participant_groups(self.participants, self.cfg)

    def run_file(self, subject):
        """The run of the configured session, or None."""
        suffix, session = self.cfg["func_suffix"], self.cfg["session"]
        if session != "baseline":
            path = (self.root / subject / f"ses-{session}" / "func"
                    / f"{subject}_ses-{session}_{suffix}")
            return path if path.exists() else None
        months = {}
        for path in self.root.glob(f"{subject}/ses-M*/func/*_{suffix}"):
            match = re.fullmatch(r"ses-M(\d+)", path.parents[1].name)
            if match:
                months[int(match.group(1))] = path
        return months[min(months)] if months else None

    def load_epochs(self, subject):
        path = self.run_file(subject)
        if path is None:
            print(f"{subject}: no {self.cfg['session']} run with "
                  f"{self.cfg['func_suffix']}, skipped")
            return None
        return np.load(path).astype(float).T[None]
