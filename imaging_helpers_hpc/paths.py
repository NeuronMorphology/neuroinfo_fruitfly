from __future__ import annotations

import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

class MetricPaths:
    def __init__(self):
        self.metric_root = Path("metrics")
        self.metric_biapy = self.metric_root / 'biapy'
        self.metric_ppp = self.metric_root / 'ppp'

class BiapyDataPaths:
    def __init__(self, config_name:str | Path):
        # Zarr to Tiff converted input files for training BiaPy model
        self.BIAPY_TEST_RAW_DIR = Path("fisbe/biapy/test/raw")

        # Getting the images data of the model results
        self.result_root = Path(f"biapy_work_folder/results/{config_name}/results/{config_name}_1")
        self.per_image = self.result_root / "per_image"
        self.per_image_instances = self.result_root / "per_image_instances"
        self.watershed = self.result_root / "watershed"

DATASET_CATEGORIES = ('fisbe', 'synthetic', 'flylight')


def dataset_dir(name: str | Path, project_root: str | Path = './') -> Path:
    """datasets/<category>/<name> for a dataset name (unique across categories; see datasets/README.md).

    Falls back to datasets/fisbe/<name> when no category holds it yet.
    """
    base = Path(project_root) / 'datasets'
    for category in DATASET_CATEGORIES:
        if (base / category / name).is_dir():
            return base / category / name
    return base / 'fisbe' / name


class FisbeDataPaths:
    def __init__(self, project_root:str | Path = './', data_root: str | Path = 'completely'):
        # data_root is a dataset name, resolved under datasets/{fisbe,synthetic,flylight}/
        self.root = dataset_dir(data_root, project_root)
        
        self.test_dir = self.root / 'test'
        self.train_dir = self.root / 'train'
        self.val_dir = self.root / 'val'
        
        self.paths = {
            'root': self.root,
            'train': self.train_dir,
            'test': self.test_dir,
            'val': self.val_dir,
        }

class AnalysisOutputPaths():
    def __init__(self, output_root:str):
        self.output_root = Path(output_root)
        self.output_images = self.output_root / "images"
        
        self.output_images.mkdir(parents=True, exist_ok=True)
