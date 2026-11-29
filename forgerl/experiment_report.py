import argparse,json,hashlib,platform,subprocess
from pathlib import Path
def main():
    p=argparse.ArgumentParser(); p.add_argument("--output",required=True); p.add_argument("--config",required=True); p.add_argument("artifacts",nargs="+"); a=p.parse_args()
    config=json.loads(Path(a.config).read_text())
    if not {"dataset_revision","model_revision","evaluator_version","generation_settings","hardware"}<=config.keys(): raise ValueError("missing provenance")
    artifacts={}
    for name in a.artifacts:
        path=Path(name); artifacts[name]={"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"bytes":path.stat().st_size}
    Path(a.output).write_text(json.dumps({"git_sha":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"python":platform.python_version(),"config":config,"artifacts":artifacts},indent=2))
if __name__=="__main__": main()
