import os
import time
import json
import yaml
import hashlib
from typing import Dict, Any

class MLflowTracker:
    def __init__(self, tracking_uri: str = "mlruns"):
        self.tracking_uri = tracking_uri
        self.experiment_id = "0"
        self.experiment_name = "Default"
        self.active_run_id = None
        self.active_run_name = None
        os.makedirs(self.tracking_uri, exist_ok=True)

    def set_experiment(self, experiment_name: str) -> str:
        self.experiment_name = experiment_name
        self.experiment_id = hashlib.md5(experiment_name.encode('utf-8')).hexdigest()[:8]
        exp_dir = os.path.join(self.tracking_uri, self.experiment_id)
        os.makedirs(exp_dir, exist_ok=True)
        meta_file = os.path.join(exp_dir, "meta.yaml")
        if not os.path.exists(meta_file):
            meta_data = {
                "artifact_location": f"file://{os.path.abspath(exp_dir)}",
                "creation_time": int(time.time() * 1000),
                "experiment_id": self.experiment_id,
                "last_update_time": int(time.time() * 1000),
                "lifecycle_stage": "active",
                "name": self.experiment_name
            }
            with open(meta_file, "w") as f: yaml.dump(meta_data, f)
        return self.experiment_id

    def start_run(self, run_name: str) -> str:
        self.active_run_name = run_name
        self.active_run_id = hashlib.md5(f"{self.experiment_id}_{run_name}_{time.time()}".encode('utf-8')).hexdigest()[:16]
        run_dir = os.path.join(self.tracking_uri, self.experiment_id, self.active_run_id)
        os.makedirs(os.path.join(run_dir, "params"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "metrics"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "artifacts"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "tags"), exist_ok=True)
        
        meta_data = {
            "artifact_uri": f"file://{os.path.abspath(run_dir)}/artifacts",
            "end_time": None, "experiment_id": self.experiment_id,
            "lifecycle_stage": "active", "run_id": self.active_run_id,
            "run_name": self.active_run_name, "run_uuid": self.active_run_id,
            "start_time": int(time.time() * 1000), "status": 1
        }
        with open(os.path.join(run_dir, "meta.yaml"), "w") as f: yaml.dump(meta_data, f)
        return self.active_run_id

    def log_param(self, key: str, value: Any):
        if not self.active_run_id: return
        p_path = os.path.join(self.tracking_uri, self.experiment_id, self.active_run_id, "params", key)
        with open(p_path, "w") as f: f.write(str(value))

    def log_params(self, params_dict: Dict[str, Any]):
        for k, v in params_dict.items(): self.log_param(k, v)

    def log_metric(self, key: str, value: float, step: int = 0):
        if not self.active_run_id: return
        m_path = os.path.join(self.tracking_uri, self.experiment_id, self.active_run_id, "metrics", key)
        with open(m_path, "a") as f: f.write(f"{int(time.time()*1000)} {value} {step}\n")

    def log_metrics(self, metrics_dict: Dict[str, float]):
        for k, v in metrics_dict.items(): self.log_metric(k, float(v))

    def log_artifact(self, local_path: str, artifact_path: str = ""):
        if not self.active_run_id: return
        dest_dir = os.path.join(self.tracking_uri, self.experiment_id, self.active_run_id, "artifacts", artifact_path)
        os.makedirs(dest_dir, exist_ok=True)
        dest_file = os.path.join(dest_dir, os.path.basename(local_path))
        with open(local_path, "rb") as src, open(dest_file, "wb") as dst: dst.write(src.read())

    def log_dict(self, dictionary: Dict[str, Any], artifact_file: str):
        if not self.active_run_id: return
        dest_file = os.path.join(self.tracking_uri, self.experiment_id, self.active_run_id, "artifacts", artifact_file)
        os.makedirs(os.path.dirname(dest_file), exist_ok=True)
        with open(dest_file, "w") as f: json.dump(dictionary, f, indent=2)

    def end_run(self, status: str = "FINISHED"):
        if not self.active_run_id: return
        run_dir = os.path.join(self.tracking_uri, self.experiment_id, self.active_run_id)
        meta_file = os.path.join(run_dir, "meta.yaml")
        if os.path.exists(meta_file):
            with open(meta_file, "r") as f: meta = yaml.safe_load(f)
            meta["end_time"] = int(time.time() * 1000)
            meta["status"] = 3 if status == "FINISHED" else 4
            with open(meta_file, "w") as f: yaml.dump(meta, f)
        self.active_run_id = None
        self.active_run_name = None
