"""An adapter trained on this machine (serve/train) into the library (LoraLibrary's `add_trained`): the same audit,
conversion, canary and registry write as a download, from a local PEFT folder. Its source is `{"type": "trained", "job",
"version"}`; another version of the same job takes its place (`_switch`), an older one too (rollback). The files are
copied to `<models dir>/<id>-v<N>`: removing the adapter never touches the job's folder."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

FILES = ("adapter_config.json", "adapter_model.safetensors")


class Trained:
    def add_trained(self, ident: str, folder, *, job: str, version: int, alias: str | None = None, adapters=(),
                    about: str = "", defaults: dict | None = None) -> dict:
        """Add version `version` of job `job` as adapter `ident` (status testing, with the hidden alias `alias`, which
        stacks it over `adapters` and has `defaults`), or put it in the place of the version `ident` holds now; the operation started."""
        from serve.engine import lora_library as ll
        if not isinstance(ident, str) or not ll.NAME.fullmatch(ident) or "." in ident:
            raise ll.Refused('id: letters, digits, "-" and "_"')
        folder, about = Path(folder), ll._about(about)
        if not all((folder / f).is_file() for f in FILES):
            raise ll.Refused(f"version v{version} has no adapter files")
        reg = self.registry()
        entry = reg["adapters"].get(ident)
        source = {"type": "trained", "job": job, "version": version}
        if entry is not None:
            have = entry.get("source") or {}
            if have.get("type") != "trained" or have.get("job") != job:
                raise ll.Refused(f"{ident}: the library's adapter of that name is not from this job")
            if have.get("version") == version:
                raise ll.Refused(f"{ident}: version v{version} is in the library already")
        else:
            alias = alias or self._alias_for(reg, ident)
            if not ll.NAME.fullmatch(alias) or alias in reg["aliases"]:
                raise ll.Refused(f"alias {alias!r}: a free alias name")

        def run(step):
            peft, files = self._copy_trained(ident, folder, version, step)
            source["files"] = files
            if entry is None:
                local = {"peft": peft, "files": files, "rev": f"v{version}", "adapters": list(adapters), "defaults": defaults,
                         "entry": {"source": source, "reason": f"trained on this machine (job {job})",
                                   "canary": {"allow_same": True}, "update": {"available": False}}}
                self._add(ident, "", local["rev"], "", "", alias, step, 1.0, about, 16, local)
                return

            def changes(t):
                t.update(source=source, previous={"path": entry.get("path"), "engine_name": ll.engine_name(entry, ident),
                                                  "version": entry["source"]["version"]})
            self._switch(ident, self._new_name(ident, f"v{version}", ll.bits_of(entry)), peft, ll.bits_of(entry), step, changes)
        return self.start("add" if entry is None else "update", ident, run)

    def _copy_trained(self, ident: str, folder: Path, version: int, step) -> tuple[Path, dict]:
        """The version's two files, audited, as `<models dir>/<id>-v<N>` and {file: {sha256, size}}."""
        from serve.engine import lora_library as ll
        name = f"{ident}-v{version}"
        stage = self.models_dir / ".staging" / f"{name}-{ll.stamp()}"
        try:
            (stage / name).mkdir(parents=True)
            files = {}
            step("copying the trained files")
            for f in FILES:
                shutil.copyfile(folder / f, stage / name / f)
                digest, size = hashlib.sha256(), 0
                with open(stage / name / f, "rb") as fh:
                    while chunk := fh.read(1 << 20):
                        digest.update(chunk)
                        size += len(chunk)
                files[f] = {"sha256": digest.hexdigest(), "size": size}
            step("auditing")
            verdict = self._hooks()[1](str(stage / name), strength=1.0)
            if verdict is False or (isinstance(verdict, dict) and verdict.get("ok") is False):
                why = verdict.get("errors") if isinstance(verdict, dict) else verdict
                raise RuntimeError(f"the audit refused it: {'; '.join(map(str, why)) if isinstance(why, list) else why}")
            return self._publish(stage, name, False, files, step), files
        finally:
            shutil.rmtree(stage, ignore_errors=True)
            try:
                (self.models_dir / ".staging").rmdir()
            except OSError:
                pass
