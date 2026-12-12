"""Read shared project variables from the variables directory."""

import json
from pathlib import Path


class Variable:
    def __init__(self, project_root: Path = Path(__file__).resolve().parent):
        self.project_root = Path(project_root).resolve()

    def get(self, name: str) -> dict:
        """Read variables/<name>.json as a dictionary."""
        if not name or Path(name).name != name:
            raise ValueError(f"Expected a variable file name such as 'paths', got {name!r}")
        path = self.project_root / "variables" / f"{name}.json"
        with path.open(encoding="utf-8") as file:
            values = json.load(file)
        if not isinstance(values, dict):
            raise ValueError(f"Expected a JSON object in {path}")
        return values

    def get_alias(self) -> dict:
        """Return the model alias to repository ID mapping."""
        return self.get("alias")

    def get_paths(self) -> dict[str, Path]:
        """Return configured directories as absolute paths."""
        paths = {}
        for key, value in self.get("paths").items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Expected a nonempty path for {key!r} in variables/paths.json")
            paths[key] = self.project_root / Path(value).expanduser()
        return paths

    def get_const(self) -> dict:
        """Return shared constants from variables/const.json."""
        constants = self.get("const")
        key = "quantization_setting_filename"
        if key in constants:
            value = constants[key]
            if not isinstance(value, str) or not value.strip() or value == ".." or Path(value).name != value:
                raise ValueError(f"Expected a filename for {key!r} in variables/const.json")
        return constants


variable = Variable()
